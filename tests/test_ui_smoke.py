"""Headless GUI smoke tests. Run with QT_QPA_PLATFORM=offscreen.

No audio device or MIDI port is ever opened here: the window gets injected
device/port providers and its engine is never started.
"""

from __future__ import annotations

import gc
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QPoint, QSettings, Qt
from PyQt6.QtGui import QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from voxmidi.audio.devices import InputDevice
from voxmidi.audio.engine import Engine, EngineState
from voxmidi.dsp.keydetect import KeySuggestion
from voxmidi.dsp.scales import SCALE_NAMES, pitch_class_mask
from voxmidi.ui import theme as _theme
from voxmidi.ui.key_tab import KeyTab
from voxmidi.ui.main_window import NO_PORT, SCALES_UI, MainWindow
from voxmidi.ui.note_wheel import NoteWheel
from voxmidi.triggers.bank import MAX_TRIGGERS, TriggerInfo
from voxmidi.ui.trigger_ui import TakeDots
from voxmidi.ui.piano import FIRST_NOTE, LAST_NOTE, PianoKeyboard

FAKE_OUTPUTS = [("Fake Speakers  [WASAPI]", 11), ("Fake Headphones  [MME]", 12)]
FAKE_INPUTS = [
    InputDevice(3, "Fake Mic", "Windows WASAPI", 1, 48000.0),
    InputDevice(7, "Fake Interface", "ASIO", 2, 48000.0),
]


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    _theme.ensure_fusion(app)   # like main(): the style is set once, before any window (changing it later crashes Qt)
    yield app


@pytest.fixture(autouse=True)
def _collect():
    yield
    gc.collect()


@pytest.fixture(autouse=True)
def _no_real_audio(monkeypatch):
    """The built-in sound engine never opens an output stream in these tests."""
    from voxmidi.sounds.engine import SoundEngine
    monkeypatch.setattr(SoundEngine, "start", lambda self: None)


def _image_is_not_blank(img: QImage) -> bool:
    ptr = img.constBits()
    ptr.setsize(img.sizeInBytes())
    arr = np.frombuffer(ptr, dtype=np.uint8)
    return bool(arr.size) and int(arr.max()) != int(arr.min())


def _make_window(tmp_path, ports=(), virtual=None, engine=None):
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    engine = engine or Engine()
    engine.port_calls = []
    engine.set_midi_port = lambda n: engine.port_calls.append(n)  # never open a real MIDI port
    engine.sound_calls = []
    engine.set_sound_enabled = lambda on, device=None: engine.sound_calls.append((on, device))  # never open audio
    win = MainWindow(engine, settings=settings, list_inputs=lambda: list(FAKE_INPUTS),
                     default_input=lambda: FAKE_INPUTS[0], list_ports=lambda: list(ports),
                     find_virtual_port=lambda: virtual, autostart_timers=False,
                     trigger_path=str(tmp_path / "triggers.json"),  # never the real %LOCALAPPDATA% file
                     profiles_folder=str(tmp_path / "profiles"), list_outputs=lambda: list(FAKE_OUTPUTS))
    return win, engine, settings


def test_note_wheel_renders(qapp):
    w = NoteWheel()
    w.resize(400, 400)
    w.set_key_mask(pitch_class_mask(0, "Major"))
    w.set_state(note=69, cents=-23.0, f0=437.0, raw_midi=68.77)
    img = QImage(400, 400, QImage.Format.Format_ARGB32)
    img.fill(0)
    w.render(img)
    assert _image_is_not_blank(img)

    # unvoiced: no note, no needle
    w.set_state(note=None, cents=0.0, f0=0.0, raw_midi=None)
    img2 = QImage(400, 400, QImage.Format.Format_ARGB32)
    img2.fill(0)
    w.render(img2)
    assert _image_is_not_blank(img2)
    assert img != img2
    w.deleteLater()


def test_main_window_update_path(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    assert not engine.running
    assert win.input_combo.count() == 2
    assert win.input_combo.currentText() == " ".join(FAKE_INPUTS[0].label.split())
    assert engine.config.device == 3
    assert win.port_combo.itemText(0) == NO_PORT
    assert "Custom" not in SCALES_UI and win.scale_combo.count() == len(SCALES_UI)
    assert not win.banner.isHidden()  # no MIDI port selected -> setup banner visible

    fake = EngineState(running=True, f0=440.0, raw_midi=69.1, note=69, cents=10.0, level_db=-30.0,
                       gate_open=True, gate_db=-50.0, midi_port="x", samplerate=48000,
                       stream_latency_ms=10.0, dispatch_ms=0.2, cpu_analysis_pct=3.0,
                       cpu_process_pct=5.0, hop_us_avg=120.0, hop_us_max=300.0, error="boom")
    engine.snapshot = lambda: fake
    win._poll()
    win._update_status()
    assert win.wheel._note == 69
    assert "boom" in win.error_label.text()
    assert "48.0 kHz" in win.stats_label.text()

    win.grab()  # whole window paints
    win.close()  # engine.shutdown() on a never-started engine must be safe
    win.deleteLater()


def test_controls_reach_engine(qapp, tmp_path):
    calls = []
    win, engine, settings = _make_window(tmp_path, ports=["loopMIDI Port", "VoxMIDI"], virtual="VoxMIDI")
    engine.set_midi_port = lambda n: calls.append(("port", n))
    assert engine.port_calls == ["VoxMIDI"]  # applied at construction
    engine.set_gate_db = lambda d: calls.append(("gate", d))
    engine.set_melody_channel = lambda c: calls.append(("chan", c))
    keys = []
    engine.set_key = lambda k: keys.append(k)

    assert win.port_combo.currentData() == "VoxMIDI"  # preselected virtual port
    assert win.banner.isHidden()

    win.gate_slider.setValue(-40)
    win.channel_spin.setValue(5)
    win.root_combo.setCurrentIndex(2)
    win.scale_combo.setCurrentText("Natural minor")
    assert ("gate", -40.0) in calls and ("chan", 4) in calls
    assert keys[-1].root == 2 and keys[-1].scale == "Natural minor"
    assert list(win.wheel._mask) == list(pitch_class_mask(2, "Natural minor"))

    win.port_combo.setCurrentIndex(0)
    assert calls[-1] == ("port", None)
    assert not win.banner.isHidden()

    # settings persisted
    assert settings.value("gate_db", type=int) == -40
    assert settings.value("channel", type=int) == 5
    assert settings.value("key_scale", type=str) == "Natural minor"
    win.close()

    # ...and restored by a new window
    win2, _, _ = _make_window(tmp_path, ports=["loopMIDI Port", "VoxMIDI"], virtual="VoxMIDI")
    assert win2.gate_slider.value() == -40
    assert win2.channel_spin.value() == 5
    assert win2.scale_combo.currentText() == "Natural minor"
    win2.close()
    win.deleteLater()
    win2.deleteLater()


# -- performance controls -------------------------------------------------------------------

def _render(w, size=400) -> QImage:
    w.resize(size, size)
    return _render_rect(w, size, size)


def _render_rect(w, width, height) -> QImage:
    img = QImage(width, height, QImage.Format.Format_ARGB32)
    img.fill(0)
    w.render(img)
    return img


def _recorder(engine):
    """Replace every performance-control engine entry point with a recorder; returns the call list."""
    calls = []
    for name in ("set_pitch_enabled", "set_octave", "set_stickiness", "set_bend", "set_key", "set_mutes",
                 "set_auto_key", "reset_key_detection"):
        setattr(engine, name, (lambda n: lambda *a, **k: calls.append((n, *a)))(name))
    return calls


def _release_holds(win):
    win._key_hold_until = 0.0
    win._mute_hold_until = 0.0


def _click(widget, x, y):
    QTest.mouseClick(widget, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(int(x), int(y)))


def test_note_wheel_muted_renders_and_differs(qapp):
    w = NoteWheel()
    w.set_key_mask(pitch_class_mask(0, "Major"))
    plain = _render(w)
    w.set_muted({2, 7})
    muted = _render(w)
    assert _image_is_not_blank(muted)
    assert plain != muted
    w.set_muted(set())
    assert _render(w) == plain
    w.set_bend(0.8)
    assert _render(w) != plain  # bend indicator drawn
    w.deleteLater()


def test_note_wheel_click_emits_pitch_class(qapp):
    w = NoteWheel()
    w.resize(400, 400)
    got = []
    w.pcClicked.connect(got.append)
    for pc in range(12):
        p = w.pc_centre(pc)
        _click(w, p.x(), p.y())
    assert got == list(range(12))
    # the hole in the middle and the corners are not segments
    _click(w, 200, 200)
    _click(w, 2, 2)
    assert got == list(range(12))
    w.deleteLater()


def test_piano_renders_and_click_emits_note(qapp):
    pn = PianoKeyboard()
    pn.resize(600, 96)
    pn.set_allowed_mask(pitch_class_mask(0, "Major"))
    plain = _render_rect(pn, 600, 96)
    assert _image_is_not_blank(plain)
    pn.set_muted({1}, {60, 64})
    pn.set_active(62)
    assert _render_rect(pn, 600, 96) != plain
    got = []
    pn.noteClicked.connect(got.append)
    expect = []
    for n in range(FIRST_NOTE, LAST_NOTE + 1):
        r = pn.key_rect(n)
        y = r.height() * 0.3 if n % 12 in (1, 3, 6, 8, 10) else r.height() * 0.85
        _click(pn, r.center().x(), y)
        expect.append(n)
    assert got == expect
    pn.set_allowed_mask(np.ones(128, dtype=bool))  # 128-wide masks are accepted too
    pn.deleteLater()


def test_performance_controls_reach_engine(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    calls = _recorder(engine)

    win.stickiness_slider.setValue(80)
    assert ("set_stickiness", 0.8) in calls
    win.octave_spin.setValue(-2)
    assert ("set_octave", -2) in calls
    win.pitch_check.setChecked(False)
    assert ("set_pitch_enabled", False) in calls

    win.bend_mode_combo.setCurrentIndex(1)
    assert calls[-1] == ("set_bend", True, "trubend", 2)
    win.bend_range_spin.setValue(7)
    assert calls[-1] == ("set_bend", True, "trubend", 7)
    win.bend_check.setChecked(False)
    assert calls[-1] == ("set_bend", False, "trubend", 7)
    assert not win.bend_mode_combo.isEnabled()

    # auto key checkbox
    win.auto_check.setChecked(False)
    assert ("set_auto_key", False) in calls
    win.auto_check.setChecked(True)
    assert calls[-1] == ("set_auto_key", True)

    # re-detect resets detection and turns auto on
    win.auto_check.setChecked(False)
    calls.clear()
    win.redetect_btn.click()
    assert calls[0] == ("reset_key_detection",) and ("set_auto_key", True) in calls
    assert win.auto_check.isChecked()

    # a user-picked key goes through set_key and switches the checkbox off (mutes are carried along)
    win._set_mutes({1}, {60})
    calls.clear()
    win.root_combo.setCurrentIndex(7)
    k = [c for c in calls if c[0] == "set_key"][-1][1]
    assert (k.root, k.scale, set(k.muted_pcs), set(k.muted_notes)) == (7, "Chromatic", {1}, {60})
    assert not win.auto_check.isChecked()

    # settings persisted
    assert settings.value("stickiness", type=int) == 80
    assert settings.value("octave", type=int) == -2
    assert settings.value("pitch_enabled", type=bool) is False
    assert settings.value("bend_mode", type=str) == "trubend"
    assert settings.value("bend_range", type=int) == 7
    assert settings.value("auto_key", type=bool) is False
    assert settings.value("muted_pcs", type=str) == "1"
    assert settings.value("muted_notes", type=str) == "60"
    win.close()

    # ...restored and pushed to the engine by a new window
    win2, engine2, _ = _make_window(tmp_path)
    assert win2.stickiness_slider.value() == 80 and win2.octave_spin.value() == -2
    assert not win2.pitch_check.isChecked() and not win2.bend_check.isChecked()
    assert win2.bend_mode_combo.currentData() == "trubend" and win2.bend_range_spin.value() == 7
    assert not win2.auto_check.isChecked() and win2.root_combo.currentIndex() == 7
    assert engine2.stickiness == 0.8 and engine2.octave == -2 and engine2.pitch_enabled is False
    assert engine2.bend == (False, "trubend", 7)
    assert engine2.auto_key is False and engine2.key.root == 7
    assert engine2.key.muted_pcs == {1} and engine2.key.muted_notes == {60}
    win2.close()
    win.deleteLater()
    win2.deleteLater()


def test_defaults_are_engine_defaults(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    assert win.stickiness_slider.value() == 50 and win.octave_spin.value() == 0
    assert win.bend_check.isChecked() and win.bend_range_spin.value() == 2
    assert win.bend_mode_combo.currentData() == "intellibend"
    assert win.auto_check.isChecked() and engine.auto_key is True  # auto key on: no set_key at start
    assert engine.key.scale == "Chromatic"
    assert win.tabs.count() == 5 and [win.tabs.tabText(i) for i in range(5)] == ["Play", "Train", "Key", "Assign", "Chords"]
    for sp in (win.octave_spin, win.bend_range_spin, win.channel_spin):
        assert sp.locale().name() == "C"
    win.close()
    win.deleteLater()


def test_mute_toggles_reach_engine(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    calls = _recorder(engine)

    win.wheel.pcClicked.emit(4)
    assert calls[-1] == ("set_mutes", frozenset({4}), frozenset())
    assert win.wheel._muted == {4} and win.piano._muted_pcs == {4}
    win.piano.noteClicked.emit(64)
    assert calls[-1] == ("set_mutes", frozenset({4}), frozenset({64}))
    win.piano.noteClicked.emit(64)  # toggles back
    assert calls[-1] == ("set_mutes", frozenset({4}), frozenset())
    win.wheel.pcClicked.emit(4)
    assert calls[-1] == ("set_mutes", frozenset(), frozenset())
    assert not any(c[0] == "set_key" for c in calls)  # mutes never touch the key / auto key

    # real clicks on the widgets take the same path
    p = win.wheel.pc_centre(9)
    win.wheel.resize(400, 400)
    p = win.wheel.pc_centre(9)
    _click(win.wheel, p.x(), p.y())
    assert calls[-1] == ("set_mutes", frozenset({9}), frozenset())
    win.close()
    win.deleteLater()


def test_state_drives_key_ui_without_set_key(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    calls = _recorder(engine)
    _release_holds(win)

    sug = (KeySuggestion(2, "Mixolydian", 0.72, 0.4), KeySuggestion(7, "Major", 0.65, 0.2),
           KeySuggestion(9, "Natural minor", 0.5, 0.1))
    fake = EngineState(key_root=2, key_scale="Mixolydian", auto_key=True, key_suggestions=sug,
                       key_voiced_s=4.2, muted_pcs=frozenset({1}), muted_notes=frozenset({50}), note=62,
                       bend_semitones=0.7)
    engine.snapshot = lambda: fake
    win._poll()

    assert calls == []  # following the engine never calls the engine
    assert win.root_combo.currentIndex() == 2 and win.scale_combo.currentText() == "Mixolydian"
    assert win.auto_check.isChecked()
    assert win.key_label.text() == "D Mixolydian (auto)"
    assert list(win.wheel._mask) == list(pitch_class_mask(2, "Mixolydian"))
    assert win.wheel._muted == {1} and win.piano._muted_notes == {50}
    assert win.piano._active == 62 and win.wheel._bend == 0.7
    vis = [b for b in win.suggestion_buttons if not b.isHidden()]
    assert [b.text() for b in vis] == ["D Mixolydian  72%", "G Major  65%", "A Natural minor  50%"]

    # a later auto-key change is followed too
    fake2 = EngineState(key_root=9, key_scale="Natural minor", auto_key=True, key_suggestions=sug[:1])
    engine.snapshot = lambda: fake2
    win._poll()
    assert win.root_combo.currentIndex() == 9 and win.scale_combo.currentText() == "Natural minor"
    assert win.key_label.text() == "A Natural minor (auto)"
    assert len([b for b in win.suggestion_buttons if not b.isHidden()]) == 1
    assert calls == []

    # before anything is detected: Chromatic + listening progress
    fake3 = EngineState(auto_key=True, key_voiced_s=2.1)
    engine.snapshot = lambda: fake3
    win._poll()
    assert win.key_label.text() == "Chromatic" and "listening... 2.1 s" in win.key_status.text()
    assert all(b.isHidden() for b in win.suggestion_buttons)

    # the engine echoing a stale key right after a user action is ignored
    win.root_combo.setCurrentIndex(5)
    engine.snapshot = lambda: fake
    win._poll()
    assert win.root_combo.currentIndex() == 5 and not win.auto_check.isChecked()
    win.grab()
    win.close()
    win.deleteLater()


def test_suggestion_button_reaches_engine(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    calls = _recorder(engine)
    _release_holds(win)
    sug = (KeySuggestion(2, "Dorian", 0.8, 0.5), KeySuggestion(0, "Major", 0.6, 0.2))
    engine.snapshot = lambda: EngineState(auto_key=True, key_suggestions=sug, key_voiced_s=5.0)
    win._poll()
    win.suggestion_buttons[1].click()
    k = [c for c in calls if c[0] == "set_key"][-1][1]
    assert (k.root, k.scale) == (0, "Major")
    assert not win.auto_check.isChecked()
    assert win.root_combo.currentIndex() == 0 and win.scale_combo.currentText() == "Major"
    assert win.key_label.text() == "C Major"
    win.close()
    win.deleteLater()


def test_settings_migration_discards_old_input_device(qapp, tmp_path):
    ini = tmp_path / "s.ini"
    s0 = QSettings(str(ini), QSettings.Format.IniFormat)
    s0.setValue("input_device", "X [WASAPI]")  # no settings_version: written by an early build
    s0.setValue("exclusive", True)
    s0.sync()
    del s0
    win, engine, settings = _make_window(tmp_path)
    assert settings.value("input_device", "", type=str) != "X [WASAPI]"
    assert settings.value("settings_version", 0, type=int) == 2
    assert win.exclusive_check.isChecked()  # other settings survive
    win.close()
    win.deleteLater()

    # a pre-v2 pick that still exists in the list is dropped too (the new default wins once)...
    s1 = QSettings(str(ini), QSettings.Format.IniFormat)
    s1.remove("settings_version")
    s1.setValue("input_device", " ".join(FAKE_INPUTS[1].label.split()))
    s1.sync()
    del s1
    win2, _, _ = _make_window(tmp_path)
    assert win2.input_combo.currentText() == " ".join(FAKE_INPUTS[0].label.split())
    win2.close()
    win2.deleteLater()

    # ...but at version 2 the user's choice is kept
    s2 = QSettings(str(ini), QSettings.Format.IniFormat)
    s2.setValue("input_device", " ".join(FAKE_INPUTS[1].label.split()))
    s2.sync()
    del s2
    win3, _, _ = _make_window(tmp_path)
    assert win3.input_combo.currentText() == " ".join(FAKE_INPUTS[1].label.split())
    win3.close()
    win3.deleteLater()


# -- triggers ---------------------------------------------------------

def _info(tid, name, note=36, mode="dynamic", takes=0):
    return TriggerInfo(tid, name, note, mode, takes)


def _yes(win):
    win._confirm = lambda *a, **k: True


def test_train_tab_add_limit_edit_delete(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    _yes(win)
    bank = engine.trigger_bank
    assert win.tabs.tabText(1) == "Train" and win.train_tab is win.tabs.widget(1)
    assert "repeat the sound 12 times" in win.train_intro.text()
    assert not win.train_empty_label.isHidden() and win._cards == {}

    for _ in range(MAX_TRIGGERS):
        assert win.add_btn.isEnabled()
        win.add_btn.click()
    assert len(win._cards) == MAX_TRIGGERS == len(bank.infos())
    assert [i.note for i in bank.infos()] == [36, 38, 42, 46, 49, 51, 39, 45]
    assert not win.add_btn.isEnabled() and not win.play_add_btn.isEnabled()
    assert win.train_empty_label.isHidden()
    win.add_btn.click()  # disabled: nothing happens
    win._add_trigger()   # even when forced: the engine refuses a 9th
    assert len(bank.infos()) == MAX_TRIGGERS
    assert "Maximum" in win._ui_error

    tid = bank.infos()[0].id
    card = win._cards[tid]
    card.name_edit.setText("Kick")
    card.name_edit.editingFinished.emit()
    assert bank.get(tid).name == "Kick"
    card.name_edit.setText("   ")  # an empty name is refused and reverts
    card.name_edit.editingFinished.emit()
    assert bank.get(tid).name == "Kick" and card.name_edit.text() == "Kick"

    card.note_spin.setValue(40)
    assert bank.get(tid).note == 40
    assert card.note_combo.currentData() == 40 and "Electric Snare" in card.note_combo.currentText()
    idx = card.note_combo.findData(49)
    card.note_combo.setCurrentIndex(idx)  # picking a GM name drives the same path
    assert bank.get(tid).note == 49 and card.note_spin.value() == 49
    card.note_spin.setValue(100)  # not a GM drum: the combo shows "other"
    assert bank.get(tid).note == 100 and card.note_combo.currentData() == -1
    card.note_spin.setValue(0)
    assert bank.get(tid).note == 0

    card.velocity_combo.setCurrentIndex(1)
    assert bank.get(tid).velocity_mode == "fixed"
    card.velocity_combo.setCurrentIndex(0)
    assert bank.get(tid).velocity_mode == "dynamic"

    # nothing was recorded, so Clear is disabled; Delete removes the card and frees a slot
    assert not card.clear_btn.isEnabled()
    card.delete_btn.click()
    assert tid not in win._cards and bank.get(tid) is None and len(win._cards) == MAX_TRIGGERS - 1
    assert win.add_btn.isEnabled() and win.play_add_btn.isEnabled()

    win._confirm = lambda *a, **k: False  # declined confirmation keeps it
    other = next(iter(win._cards.values()))
    other.delete_btn.click()
    assert len(bank.infos()) == MAX_TRIGGERS - 1
    win.grab()
    win.close()
    win.deleteLater()


def test_record_button_needs_running_engine(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    win.add_btn.click()
    tid = engine.trigger_bank.infos()[0].id
    card = win._cards[tid]
    assert not engine.running and not card.record_btn.isEnabled()
    assert card.record_btn.toolTip() == "Press Start first"
    assert engine.trigger_bank.training_id is None  # adding did not start a recording

    # engine "running": adding starts recording at once; Record starts it and Stop ends it
    started = []
    engine.start_training = lambda t: started.append(("start", t))
    engine.stop_training = lambda: started.append(("stop",))
    win._engine_running = lambda: True
    win.add_btn.click()
    new_id = engine.trigger_bank.infos()[-1].id
    assert started == [("start", new_id)]
    assert win._cards[tid].record_btn.isEnabled()
    win._cards[tid].record_btn.click()
    assert started[-1] == ("start", tid)
    engine.snapshot = lambda: EngineState(triggers=engine.trigger_bank.infos(), training_id=tid, training_takes=2)
    win._cards[tid].record_btn.click()
    assert started[-1] == ("stop",)
    win.close()
    win.deleteLater()


def test_training_state_lights_circles(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    trig_file = tmp_path / "triggers.json"
    fake = EngineState(triggers=(_info(1, "Kick", 36, takes=2), _info(2, "Snare", 38, takes=12)),
                       training_id=1, training_takes=5)
    engine.snapshot = lambda: fake
    win._poll()
    c1, c2 = win._cards[1], win._cards[2]
    assert c1.dots.lit == 5 and c2.dots.lit == 12  # live count while training, stored count otherwise
    assert c1.record_btn.text() == "Stop" and c1.record_btn.isEnabled()  # can always stop
    assert "5/12" in c1.takes_label.text() and "Recording" in c1.takes_label.text()
    assert not c2.record_btn.isEnabled() and c2.clear_btn.isEnabled()
    assert not trig_file.exists()

    # the circles repaint differently with more lit
    c1.dots.resize(240, 20)
    img_a = _render_rect(c1.dots, 240, 20)
    c1.dots.set_state(9, c1.color, True)
    assert _image_is_not_blank(img_a) and _render_rect(c1.dots, 240, 20) != img_a

    # the run ends -> triggers are saved
    engine.snapshot = lambda: EngineState(triggers=(_info(1, "Kick", 36, takes=7), _info(2, "Snare", 38, takes=12)))
    win._poll()
    assert c1.dots.lit == 7 and c1.record_btn.text() == "Re-record"
    assert trig_file.exists()
    win.close()
    win.deleteLater()


def test_confusion_warning_text(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    infos = (_info(1, "Kick", 36, takes=12), _info(2, "Snare", 38, takes=12), _info(3, "Hat", 42, takes=12))
    engine.snapshot = lambda: EngineState(triggers=infos, trigger_warnings=((1, 2, 0.4),))
    win._poll()
    assert not win.warn_label.isHidden()
    assert ("'Kick' and 'Snare' sound too alike (40% mixed up) - retrain one with a more different sound."
            in win.warn_label.text())
    engine.snapshot = lambda: EngineState(triggers=infos, trigger_warnings=((1, 2, 0.4), (2, 3, 0.25)))
    win._poll()
    assert "'Snare' and 'Hat' sound too alike (25% mixed up)" in win.warn_label.text()
    engine.snapshot = lambda: EngineState(triggers=infos)
    win._poll()
    assert win.warn_label.isHidden()
    win.close()
    win.deleteLater()


def test_play_pads_flash_and_decay(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    infos = (_info(1, "Kick", 36, takes=12), _info(2, "Snare", 38, takes=12), _info(5, "Hat", 42))
    engine.snapshot = lambda: EngineState(triggers=infos)
    win._poll()
    assert set(win._pads) == {1, 2, 5} and win.pad_empty_label.isHidden()
    assert all(p.level == 0.0 and not p.lit for p in win._pads.values())
    assert "Snare" in win._pads[2].toolTip() and "Not trained" in win._pads[5].toolTip()
    win._pads[2].resize(120, 70)
    unlit = _render_rect(win._pads[2], 120, 70)

    engine.snapshot = lambda: EngineState(triggers=infos, last_hit=(2, 127, 1), trigger_hits=1)
    win._poll()
    pad = win._pads[2]
    assert pad.lit and pad.level == 1.0 and pad.velocity == 127
    assert win._pads[1].level == 0.0 and win._pads[5].level == 0.0
    assert _image_is_not_blank(_render_rect(pad, 120, 70)) and _render_rect(pad, 120, 70) != unlit

    win._poll()  # same sequence number: not a new hit, nothing restarts
    pad.tick(pad._t0 + 0.075)  # half way through the decay
    assert 0.4 < pad.level < 0.6
    win._poll()
    assert pad.level < 0.6

    win._tick_pads(pad._t0 + 1.0)  # long after: back to dark
    assert pad.level == 0.0 and not pad.lit and not win.pad_timer.isActive()
    assert pad.velocity == 127  # the last velocity stays readable

    # a quiet hit lights less; a hit on a pad that does not exist is ignored
    engine.snapshot = lambda: EngineState(triggers=infos, last_hit=(1, 40, 2))
    win._poll()
    assert 0.2 < win._pads[1].level < 0.4
    engine.snapshot = lambda: EngineState(triggers=infos, last_hit=(99, 100, 3))
    win._poll()
    win.grab()
    win.close()
    win.deleteLater()


def test_play_pane_controls(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    assert win.triggers_check.isChecked() and engine.triggers_enabled
    assert win.trig_channel_spin.value() == 10 and engine.config.trigger_channel == 9
    assert win.trig_window_slider.value() == 8 and engine.trigger_bank.window_ms == 8.0
    assert win.trig_channel_spin.locale().name() == "C"
    assert "driver buffer" in win.trig_window_slider.toolTip()

    win.triggers_check.setChecked(False)
    assert engine.triggers_enabled is False and not win.pad_host.isEnabled()
    win.trig_channel_spin.setValue(5)
    assert engine.config.trigger_channel == 4
    win.trig_window_slider.setValue(12)
    assert win.trig_window_slider.valueText() == "12 ms" and win.window_timer.isActive()
    win._apply_window()  # what the debounce timer does
    assert engine.trigger_bank.window_ms == 12.0
    assert settings.value("triggers_enabled", type=bool) is False
    assert settings.value("trigger_channel", type=int) == 5
    assert settings.value("trigger_window_ms", type=int) == 12

    # the "+" on the Play tab adds a trigger and jumps to Train
    assert win.tabs.currentIndex() == 0
    win.play_add_btn.click()
    assert win.tabs.currentWidget() is win.train_tab and len(engine.trigger_bank.infos()) == 1
    win.close()

    win2, engine2, _ = _make_window(tmp_path)
    assert not win2.triggers_check.isChecked() and win2.trig_channel_spin.value() == 5
    assert win2.trig_window_slider.value() == 12
    assert engine2.triggers_enabled is False and engine2.config.trigger_channel == 4
    assert engine2.trigger_bank.window_ms == 12.0
    win2.close()
    win.deleteLater()
    win2.deleteLater()


def test_trigger_persistence_roundtrip(qapp, tmp_path):
    path = tmp_path / "triggers.json"
    win, engine, _ = _make_window(tmp_path)
    assert not path.exists()
    win.add_btn.click()
    tid = engine.trigger_bank.infos()[0].id
    win._cards[tid].name_edit.setText("Kick")
    win._cards[tid].name_edit.editingFinished.emit()
    assert path.exists()
    win._cards[tid].note_spin.setValue(41)
    win._cards[tid].velocity_combo.setCurrentIndex(1)

    # record three takes straight into the bank (no audio), then stop through the button
    bank = engine.trigger_bank
    engine.start_training(tid)
    clip = np.random.default_rng(1).standard_normal(bank.clip_samples).astype(np.float32) * 0.3
    for _ in range(3):
        bank.add_take(clip, -20.0)
    engine._refresh_triggers()  # the analysis thread does this on every TAKE event
    win._refresh_trigger_ui()
    assert win._cards[tid].dots.lit == 3 and win._cards[tid].record_btn.text() == "Stop"
    win._cards[tid].record_btn.click()  # the engine says it is training -> Stop
    assert bank.training_id is None
    win.close()
    win.deleteLater()

    win2, engine2, _ = _make_window(tmp_path, engine=Engine())
    infos = engine2.trigger_bank.infos()
    assert [(i.name, i.note, i.velocity_mode, i.takes) for i in infos] == [("Kick", 41, "fixed", 3)]
    card = win2._cards[infos[0].id]
    assert card.name_edit.text() == "Kick" and card.note_spin.value() == 41 and card.dots.lit == 3
    assert card.velocity_combo.currentData() == "fixed"
    win2._poll()
    assert win2._pads[infos[0].id].takes == 3
    win2.close()
    win2.deleteLater()


def test_trigger_save_errors_do_not_crash(qapp, tmp_path):
    bad = tmp_path / "triggers.json"
    bad.write_text("not json", encoding="utf-8")
    win, engine, _ = _make_window(tmp_path)
    assert "cannot load triggers" in win._ui_error and not win._triggers_ok
    win.close()  # a failed load must not overwrite the file on close
    assert bad.read_text(encoding="utf-8") == "not json"
    win.deleteLater()

    win2, engine2, _ = _make_window(tmp_path)
    engine2.save_triggers = lambda path=None: (_ for _ in ()).throw(OSError("disk full"))
    win2.add_btn.click()  # a failing save is reported, not raised
    assert "cannot save triggers: disk full" in win2._ui_error
    win2.close()
    win2.deleteLater()


def test_status_bar_shows_trigger_counts(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    engine.snapshot = lambda: EngineState(running=True, samplerate=48000, trigger_hits=4, trigger_rejected=2)
    win._update_status()
    assert "hits 4 / unmatched 2" in win.stats_label.text()
    win._poll()
    assert "4" in win.trig_stats_label.text() and "2" in win.trig_stats_label.text()
    win.close()
    win.deleteLater()


def test_take_dots_widget(qapp):
    d = TakeDots()
    d.resize(240, 20)
    d.set_state(99)
    assert d.lit == 12
    d.set_state(-3)
    assert d.lit == 0
    d.deleteLater()


# -- Key tab ------------------------------------------------------------

def _custom_of(*pcs):
    return tuple(i in pcs for i in range(12))


def _key_tab_row(win, scale):
    return win.key_tab.scale_items[scale]


def test_key_tab_exists_and_lists_every_scale(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    kt = win.key_tab
    assert isinstance(kt, KeyTab) and win.tabs.tabText(2) == "Key"
    names = [kt.scale_list.topLevelItem(i).text(0) for i in range(kt.scale_list.topLevelItemCount())]
    assert names == list(SCALE_NAMES) and len(names) == 15
    kt.root_combo.setCurrentIndex(2)   # D (applies D Chromatic: fine)
    assert _key_tab_row(win, "Dorian").text(1) == "D E F G A B C"
    assert "D Dorian: D E F G A B C" in _key_tab_row(win, "Dorian").toolTip(1)
    assert _key_tab_row(win, "Major pentatonic").text(1) == "D E F# A B"
    assert len(kt.custom_buttons) == 12 and all(not b.isEnabled() for b in kt.custom_buttons)
    win.grab()
    win.close()
    win.deleteLater()


def test_key_tab_scale_selection_reaches_engine_and_keeps_mutes(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    kt = win.key_tab
    win._set_mutes({1}, {60})
    kt.root_combo.setCurrentIndex(2)
    kt.scale_list.setCurrentItem(_key_tab_row(win, "Dorian"))
    st = engine.snapshot()
    assert (st.key_root, st.key_scale) == (2, "Dorian") and st.key_custom is None
    assert set(st.muted_pcs) == {1} and set(st.muted_notes) == {60}
    assert engine.auto_key is False and not win.auto_check.isChecked() and not kt.auto_check.isChecked()
    assert list(win.wheel._mask) == list(pitch_class_mask(2, "Dorian"))
    assert win.key_label.text() == "D Dorian"
    assert win.root_combo.currentIndex() == 2 and win.scale_combo.currentText() == "Dorian"  # Play picker follows

    kt.root_combo.setCurrentIndex(9)   # changing the root applies the selected scale at the new root
    st = engine.snapshot()
    assert (st.key_root, st.key_scale) == (9, "Dorian") and set(st.muted_pcs) == {1}
    assert settings.value("key_root", type=int) == 9 and settings.value("key_scale", type=str) == "Dorian"
    win.close()
    win.deleteLater()


def test_key_tab_custom_prefills_toggles_and_last_note_stays(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    kt = win.key_tab
    win._set_mutes({1}, set())
    kt.root_combo.setCurrentIndex(2)
    kt.scale_list.setCurrentItem(_key_tab_row(win, "Dorian"))
    dorian = tuple(bool(v) for v in pitch_class_mask(2, "Dorian"))

    kt.scale_list.setCurrentItem(_key_tab_row(win, "Custom"))   # starts as a copy of D Dorian
    st = engine.snapshot()
    assert st.key_scale == "Custom" and st.key_custom == dorian
    assert tuple(b.isChecked() for b in kt.custom_buttons) == dorian
    assert all(b.isEnabled() for b in kt.custom_buttons)
    assert set(st.muted_pcs) == {1} and win.key_label.text() == "Custom"
    assert list(win.wheel._mask) == list(dorian)
    assert win.scale_combo.currentText() == "Dorian"   # the Play picker cannot show Custom: left alone

    kt.custom_buttons[3].click()   # D# on
    st = engine.snapshot()
    assert st.key_custom == _custom_of(*([i for i in range(12) if dorian[i]] + [3]))
    assert list(win.piano._allowed[:12]) == list(st.key_custom)
    kt.custom_buttons[3].click()   # and off again
    assert engine.snapshot().key_custom == dorian

    # turn everything off except one note: the last one refuses to go off
    for pc in range(12):
        if pc != 7 and kt.custom_buttons[pc].isChecked():
            kt.custom_buttons[pc].click()
    assert engine.snapshot().key_custom == _custom_of(7)
    kt.custom_buttons[7].click()
    assert kt.custom_buttons[7].isChecked() and engine.snapshot().key_custom == _custom_of(7)
    assert _key_tab_row(win, "Custom").text(1) == "G"

    # persisted along with root/scale while auto key is off
    assert settings.value("key_scale", type=str) == "Custom"
    assert settings.value("key_custom", type=str) == "000000010000"
    win.close()
    win.deleteLater()


def _fake_detection_state(**kw):
    hist = [0.0] * 12
    for pc, v in {2: 0.26, 4: 0.05, 6: 0.14, 7: 0.20, 9: 0.17, 11: 0.06, 0: 0.12}.items():
        hist[pc] = v
    sug = (KeySuggestion(2, "Mixolydian", 0.81, 0.25), KeySuggestion(7, "Major", 0.79, 0.25),
           KeySuggestion(9, "Dorian", 0.74, 0.25), KeySuggestion(4, "Natural minor", 0.6, 0.25),
           KeySuggestion(11, "Phrygian", 0.5, 0.25))
    base = dict(key_root=2, key_scale="Mixolydian", auto_key=True, key_histogram=tuple(hist),
                key_suggestions=sug, key_voiced_s=7.3)
    base.update(kw)
    return EngineState(**base)


def test_key_tab_renders_histogram_and_five_suggestions(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    kt = win.key_tab
    _release_holds(win)
    calls = _recorder(engine)
    engine.snapshot = lambda: _fake_detection_state()
    win._poll()

    assert len(kt.histogram._hist) == 12 and abs(sum(kt.histogram._hist) - 1.0) < 1e-6
    assert list(kt.histogram._mask) == list(pitch_class_mask(2, "Mixolydian"))
    kt.histogram.resize(380, 150)
    assert _image_is_not_blank(_render_rect(kt.histogram, 380, 150))
    visible = [r for r in kt.rows if not r.isHidden()]
    assert len(visible) == 5
    assert [r.name_label.text() for r in visible] == ["D Mixolydian", "G Major", "A Dorian", "E Natural minor",
                                                      "B Phrygian"]
    assert visible[0].notes_label.text() == "D E F# G A B C" and visible[0].fit_label.text() == "81%"
    assert "how sure: " in kt.sure_label.text() and "medium" in kt.sure_label.text()
    assert "0.25" in kt.sure_label.toolTip()
    assert "turns Auto key off" in visible[0].apply_btn.toolTip()
    assert kt.heard_label.text() == "Heard 7.3 s of singing"
    assert kt.empty_label.isHidden()
    assert "Sing a few phrases. Auto key locks after ~4 s" in kt.explain_label.text()
    assert kt.auto_check.isChecked() and win.auto_check.isChecked()
    shown = [b.text() for b in win.suggestion_buttons if not b.isHidden()]
    assert len(shown) == 3 and shown[0] == "D Mixolydian  81%"   # the Play tab keeps its three
    assert calls == []

    # confidence wording
    for conf, word in ((0.05, "low"), (0.2, "medium"), (0.45, "high")):
        sug = tuple(KeySuggestion(s.root, s.scale, s.score, conf) for s in _fake_detection_state().key_suggestions)
        engine.snapshot = lambda sug=sug: _fake_detection_state(key_suggestions=sug)
        win._poll()
        assert word in kt.sure_label.text()

    # Apply on row 3 (index 2): set_key with row 3's key; auto key goes off
    engine.snapshot = lambda: _fake_detection_state()
    win._poll()
    kt.rows[2].apply_btn.click()
    k = [c for c in calls if c[0] == "set_key"][-1][1]
    assert (k.root, k.scale) == (9, "Dorian")
    assert not win.auto_check.isChecked() and not kt.auto_check.isChecked()
    assert win.key_label.text() == "A Dorian"

    # nothing heard: empty state
    engine.snapshot = lambda: EngineState(auto_key=True)
    win._key_hold_until = 0.0
    win._poll()
    assert all(r.isHidden() for r in kt.rows) and not kt.empty_label.isHidden()
    win.grab()
    win.close()
    win.deleteLater()


def test_key_tab_apply_reaches_real_engine(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    _release_holds(win)
    snap = engine.snapshot
    engine.snapshot = lambda: _fake_detection_state()
    win._poll()
    engine.snapshot = snap
    win.key_tab.rows[2].apply_btn.click()
    st = engine.snapshot()
    assert (st.key_root, st.key_scale) == (9, "Dorian") and engine.auto_key is False
    win.close()
    win.deleteLater()


def test_listen_again_resets_detection_only(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    calls = _recorder(engine)
    _release_holds(win)
    engine.snapshot = lambda: _fake_detection_state()
    win._poll()
    win.key_tab.listen_btn.click()
    assert calls == [("reset_key_detection",)]   # no set_auto_key, no set_key
    assert all(r.isHidden() for r in win.key_tab.rows)
    assert win.key_tab.heard_label.text() == "Heard 0.0 s of singing"
    win.close()
    win.deleteLater()


def test_key_tab_auto_checkbox_syncs_with_play_tab(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    calls = _recorder(engine)
    win.key_tab.auto_check.setChecked(False)
    assert calls[-1] == ("set_auto_key", False) and not win.auto_check.isChecked()
    win.auto_check.setChecked(True)
    assert calls[-1] == ("set_auto_key", True) and win.key_tab.auto_check.isChecked()
    win.close()
    win.deleteLater()


def test_state_custom_key_updates_toggles_and_masks_without_set_key(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    calls = _recorder(engine)
    _release_holds(win)
    custom = _custom_of(0, 3, 7, 10)
    engine.snapshot = lambda: EngineState(key_root=0, key_scale="Custom", key_custom=custom, auto_key=False,
                                          muted_pcs=frozenset({10}))
    win._poll()
    assert calls == []
    kt = win.key_tab
    assert tuple(b.isChecked() for b in kt.custom_buttons) == custom
    assert all(b.isEnabled() for b in kt.custom_buttons)
    assert kt.scale_list.currentItem() is _key_tab_row(win, "Custom")
    assert list(win.wheel._mask) == list(custom)
    assert list(win.piano._allowed[:12]) == list(custom) and list(win.piano._allowed[36:48]) == list(custom)
    assert win.key_label.text() == "Custom" and not win.auto_check.isChecked()
    assert kt.histogram._mask.tolist() == list(custom)

    # a later custom change from the engine is followed too
    custom2 = _custom_of(2, 4, 9)
    engine.snapshot = lambda: EngineState(key_root=0, key_scale="Custom", key_custom=custom2, auto_key=False)
    win._poll()
    assert tuple(b.isChecked() for b in kt.custom_buttons) == custom2 and list(win.wheel._mask) == list(custom2)
    assert calls == []

    # and the key switching back to a named scale disables the editor again
    engine.snapshot = lambda: EngineState(key_root=2, key_scale="Dorian", auto_key=True)
    win._poll()
    assert all(not b.isEnabled() for b in kt.custom_buttons)
    assert kt.scale_list.currentItem() is _key_tab_row(win, "Dorian") and kt.root_combo.currentIndex() == 2
    win.grab()
    win.close()
    win.deleteLater()


def test_custom_scale_settings_round_trip(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    custom = _custom_of(0, 2, 3, 7, 8, 10)
    win._user_set_key(0, "Custom", custom)
    assert settings.value("key_custom", type=str) == "101100011010"
    assert settings.value("auto_key", type=bool) is False
    win.close()

    win2, engine2, _ = _make_window(tmp_path)
    assert engine2.auto_key is False
    assert engine2.key.scale == "Custom" and tuple(engine2.key.custom) == custom
    st = engine2.snapshot()
    assert st.key_scale == "Custom" and st.key_custom == custom
    assert tuple(b.isChecked() for b in win2.key_tab.custom_buttons) == custom
    assert list(win2.wheel._mask) == list(custom) and win2.key_label.text() == "Custom"
    assert win2.key_tab.scale_list.currentItem() is win2.key_tab.scale_items["Custom"]
    win2.close()

    # a corrupt string falls back to a named scale instead of crashing
    s = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    s.setValue("key_custom", "0000")
    s.sync()
    del s
    win3, engine3, _ = _make_window(tmp_path)
    assert engine3.key.scale != "Custom"
    win3.close()
    for w in (win, win2, win3):
        w.deleteLater()


# -- vowel / envelope meters and the Assign tab -----------------------------

from voxmidi.expression.trackers import DEFAULT_CONFIGS, TRACKERS  # noqa: E402
from voxmidi.ui.expression_ui import AssignTab  # noqa: E402


def _no_sweep(engine):
    """Replace the engine's MIDI-learn sweep (it starts a real thread) with a recorder."""
    calls = []
    engine.midi_learn = lambda name, seconds=1.2: calls.append(name)
    return calls


def test_assign_tab_is_fourth_and_has_every_section(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    assert win.tabs.tabText(3) == "Assign" and isinstance(win.assign_tab, AssignTab)
    assert win.tabs.widget(3) is win.assign_scroll
    assert list(win.assign_tab.cards) == list(TRACKERS) == ["aaa", "ooo", "eee", "env"]
    assert win.assign_tab.chord_spin.isEnabled() and "Chords tab" in win.assign_tab.chord_spin.toolTip()
    assert "Link to controller" in win.assign_tab.help_label.text()
    for name, card in win.assign_tab.cards.items():
        cfg = DEFAULT_CONFIGS[name]
        assert (card.cc_spin.value(), card.channel_spin.value()) == (cfg.cc, 1)
        assert not card.enabled_check.isChecked()                    # all off by default
        assert card.cc_spin.locale().name() == "C" and card.in_min_spin.locale().name() == "C"
        assert (card.calibrate_btn is None) == (name == "env")
    aaa, env = win.assign_tab.cards["aaa"], win.assign_tab.cards["env"]
    assert aaa.in_min_spin.value() == 20 and aaa.in_max_spin.value() == 90
    assert env.in_min_spin.value() == -55 and env.in_max_spin.value() == -15
    assert env.in_min_spin.minimum() == -80 and env.in_max_spin.maximum() == 0
    win.resize(1000, 700)
    win.tabs.setCurrentIndex(3)
    win.grab()
    win.close()
    win.deleteLater()


def test_play_meters_show_levels_and_toggle_trackers(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    assert list(win.tracker_meters) == list(TRACKERS)
    assert [m.cc for m in win.tracker_meters.values()] == [74, 71, 1, 11]
    assert not any(m.enabled for m in win.tracker_meters.values())

    engine.snapshot = lambda: EngineState(tracker_levels=(0.8, 0.1, 0.3, 0.6))
    win._poll()
    assert [round(m.level, 2) for m in win.tracker_meters.values()] == [0.8, 0.1, 0.3, 0.6]
    assert [round(c.bar.level, 2) for c in win.assign_tab.cards.values()] == [0.8, 0.1, 0.3, 0.6]

    # a real click on a meter enables / bypasses that tracker in the engine (a stopped Engine applies at once)
    m = win.tracker_meters["ooo"]
    m.resize(64, 120)
    _click(m, 32, 60)
    assert engine.tracker_configs["ooo"].enabled is True and m.enabled
    assert win.assign_tab.cards["ooo"].enabled_check.isChecked()
    assert not engine.tracker_configs["aaa"].enabled
    _click(m, 32, 60)
    assert engine.tracker_configs["ooo"].enabled is False and not m.enabled
    assert not win.assign_tab.cards["ooo"].enabled_check.isChecked()

    # the Assign checkbox drives the same state back to the meter
    win.assign_tab.cards["env"].enabled_check.setChecked(True)
    assert engine.tracker_configs["env"].enabled and win.tracker_meters["env"].enabled

    # painting: every meter draws, and the level changes the picture
    a = win.tracker_meters["aaa"]
    a.resize(64, 120)
    a.set_level(0.0)
    empty = _render_rect(a, 64, 120)
    assert _image_is_not_blank(empty)
    a.set_level(1.0)
    assert _render_rect(a, 64, 120) != empty
    a.set_enabled(True)
    lit = _render_rect(a, 64, 120)
    a.set_enabled(False)
    assert _render_rect(a, 64, 120) != lit                       # a disabled meter is drawn dim
    win.grab()
    win.close()
    win.deleteLater()


def test_assign_edits_reach_engine_tracker_configs(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    cards = win.assign_tab.cards
    c = cards["aaa"]
    c.cc_spin.setValue(20)
    c.channel_spin.setValue(5)
    c.in_min_spin.setValue(30)
    c.in_max_spin.setValue(80)
    c.out_min_spin.setValue(10)
    c.out_max_spin.setValue(100)
    c.smooth_spin.setValue(120)
    c.invert_check.setChecked(True)
    c.enabled_check.setChecked(True)
    cfg = engine.tracker_configs["aaa"]
    assert (cfg.cc, cfg.channel, cfg.out_min, cfg.out_max, cfg.smoothing_ms) == (20, 4, 10, 100, 120.0)
    assert abs(cfg.in_min - 0.30) < 1e-9 and abs(cfg.in_max - 0.80) < 1e-9
    assert cfg.invert is True and cfg.enabled is True
    assert win.tracker_meters["aaa"].cc == 20                    # the Play meter label follows the CC
    assert "CC 20 on MIDI channel 5" in win.tracker_meters["aaa"].toolTip()
    assert dict(engine.snapshot().tracker_configs)["aaa"].cc == 20

    e = cards["env"]                                             # env input range is in dBFS
    e.in_min_spin.setValue(-70)
    e.in_max_spin.setValue(-10)
    e.cc_spin.setValue(7)
    assert engine.tracker_configs["env"].in_min == -70.0 and engine.tracker_configs["env"].in_max == -10.0
    assert engine.tracker_configs["env"].cc == 7
    assert not engine.tracker_configs["ooo"].enabled and engine.tracker_configs["ooo"].cc == 71  # others untouched
    assert settings.value("tracker_settings", "", type=str).startswith("{")
    win.close()
    win.deleteLater()


def test_learn_button_calls_engine_and_shows_sending(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    calls = _no_sweep(engine)
    win.assign_tab.cards["eee"].learn_btn.click()
    assert calls == ["eee"]
    assert "No MIDI port" in win._ui_error            # nothing is selected in this test window

    engine.snapshot = lambda: EngineState(midi_learn="ooo")
    win._poll()
    cards = win.assign_tab.cards
    assert cards["ooo"].learn_btn.text() == "Sending..." and cards["aaa"].learn_btn.text() == "Learn"
    assert not cards["aaa"].learn_btn.isEnabled()     # no second sweep while one runs
    engine.snapshot = lambda: EngineState()
    win._poll()
    assert cards["ooo"].learn_btn.text() == "Learn" and cards["aaa"].learn_btn.isEnabled()

    # a failing engine call is reported, not raised
    engine.midi_learn = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    cards["aaa"].learn_btn.click()
    assert "boom" in win._ui_error
    win.close()
    win.deleteLater()


def test_calibrate_needs_running_engine_and_shows_state(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    cards = win.assign_tab.cards
    assert cards["env"].calibrate_btn is None
    for v in ("aaa", "ooo", "eee"):
        b = cards[v].calibrate_btn
        assert not b.isEnabled() and b.toolTip() == "Press Start first" and b.text() == "Calibrate"
        assert cards[v].badge.isHidden() and not cards[v].reset_btn.isEnabled()

    # a stopped Engine refuses calibration with a clear message (the button is disabled, so call the slot)
    win._on_calibrate_clicked("aaa")
    assert "press start first" in win._ui_error.lower()

    # "running": enabled; clicking asks the engine
    asked = []
    engine.calibrate_vowel = lambda v, seconds=2.0: asked.append(v)
    win._engine_running = lambda: True
    engine.snapshot = lambda: EngineState(running=True)
    win._poll()
    assert cards["ooo"].calibrate_btn.isEnabled() and "2 seconds" in cards["ooo"].calibrate_btn.toolTip()
    cards["ooo"].calibrate_btn.click()
    assert asked == ["ooo"]

    # calibrating state: Listening..., the others wait, the message shows
    engine.snapshot = lambda: EngineState(running=True, calibrating="aaa",
                                          calibration_message="Sing 'aaa' steadily...")
    win._poll()
    assert cards["aaa"].calibrate_btn.text() == "Listening..." and not cards["aaa"].calibrate_btn.isEnabled()
    assert not cards["eee"].calibrate_btn.isEnabled() and cards["eee"].calibrate_btn.text() == "Calibrate"
    assert win.assign_tab.calib_label.text() == "Sing 'aaa' steadily..."

    # done: badge + Reset for the calibrated vowel, the result message stays visible
    engine.snapshot = lambda: EngineState(running=True, vowels_calibrated=("aaa",),
                                          calibration_message="'aaa' calibrated from 90 frames.",
                                          formants=(780.0, 1150.0))
    win._poll()
    assert not cards["aaa"].badge.isHidden() and cards["ooo"].badge.isHidden()
    assert cards["aaa"].reset_btn.isEnabled() and not cards["ooo"].reset_btn.isEnabled()
    assert win.assign_tab.calib_label.text() == "'aaa' calibrated from 90 frames."
    assert win.assign_tab.formant_label.text() == "F1 780 Hz   F2 1150 Hz"
    engine.snapshot = lambda: EngineState(running=True)
    win._poll()
    assert win.assign_tab.formant_label.text() == "F1 -   F2 -"

    # Reset goes to the engine
    resets = []
    engine.reset_vowel = lambda v: resets.append(v)
    cards["aaa"].reset_btn.setEnabled(True)
    cards["aaa"].reset_btn.click()
    assert resets == ["aaa"]
    win.grab()
    win.close()
    win.deleteLater()


def test_calibration_finish_is_saved(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    engine.snapshot = lambda: EngineState()
    win._poll()                                                 # first look: nothing to save yet
    engine.vowel_model.calibrate("eee", [(300.0, 2400.0)] * 12)  # what the analysis thread does at the end
    engine.snapshot = lambda: EngineState(vowels_calibrated=("eee",))
    win._poll()                                                 # the UI notices and writes it down
    win2, engine2, _ = _make_window(tmp_path)
    assert engine2.vowel_model.centroids["eee"].calibrated
    assert not engine2.vowel_model.centroids["aaa"].calibrated
    win.close()
    win2.close()
    win.deleteLater()
    win2.deleteLater()


def test_melody_channel_mirrors_both_ways(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    calls = []
    engine.set_melody_channel = lambda c: calls.append(c)
    win.channel_spin.setValue(6)                                # Play -> Assign
    assert win.assign_tab.melody_spin.value() == 6 and calls == [5]
    win.assign_tab.melody_spin.setValue(9)                      # Assign -> Play
    assert win.channel_spin.value() == 9 and calls == [5, 8]
    assert settings.value("channel", type=int) == 9
    win.close()
    win.deleteLater()


def test_trigger_channel_mirrors_both_ways(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    assert win.assign_tab.trigger_spin.value() == 10
    win.trig_channel_spin.setValue(3)
    assert win.assign_tab.trigger_spin.value() == 3 and engine.config.trigger_channel == 2
    win.assign_tab.trigger_spin.setValue(12)
    assert win.trig_channel_spin.value() == 12 and engine.config.trigger_channel == 11
    assert settings.value("trigger_channel", type=int) == 12
    win.close()
    win.deleteLater()


def test_pitch_bend_mirrors_both_ways(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    calls = _recorder(engine)
    a = win.assign_tab
    assert a.bend_check.isChecked() and a.bend_range_spin.value() == 2
    assert a.bend_mode_combo.currentData() == "intellibend"

    win.bend_mode_combo.setCurrentIndex(1)                      # Play -> Assign
    assert a.bend_mode_combo.currentData() == "trubend"
    win.bend_range_spin.setValue(5)
    assert a.bend_range_spin.value() == 5 and calls[-1] == ("set_bend", True, "trubend", 5)

    a.bend_range_spin.setValue(9)                               # Assign -> Play
    assert win.bend_range_spin.value() == 9 and calls[-1] == ("set_bend", True, "trubend", 9)
    a.bend_mode_combo.setCurrentIndex(0)
    assert win.bend_mode_combo.currentData() == "intellibend" and calls[-1] == ("set_bend", True, "intellibend", 9)
    a.bend_check.setChecked(False)
    assert not win.bend_check.isChecked() and calls[-1] == ("set_bend", False, "intellibend", 9)
    assert not win.bend_range_spin.isEnabled() and not a.bend_range_spin.isEnabled()
    win.bend_check.setChecked(True)
    assert a.bend_check.isChecked() and a.bend_range_spin.isEnabled() and a.bend_mode_combo.isEnabled()
    win.close()
    win2, engine2, _ = _make_window(tmp_path)                   # mirrors are restored too
    assert win2.assign_tab.bend_range_spin.value() == 9
    assert win2.assign_tab.bend_mode_combo.currentData() == "intellibend"
    win2.close()
    win.deleteLater()
    win2.deleteLater()


def test_tracker_settings_round_trip(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    a = win.assign_tab.cards["aaa"]
    a.cc_spin.setValue(20)
    a.channel_spin.setValue(5)
    a.in_min_spin.setValue(30)
    a.in_max_spin.setValue(85)
    a.out_min_spin.setValue(10)
    a.out_max_spin.setValue(100)
    a.smooth_spin.setValue(80)
    a.invert_check.setChecked(True)
    win.tracker_meters["aaa"].clicked.emit("aaa")               # meter click: enable
    win.assign_tab.cards["env"].in_min_spin.setValue(-65)
    win.assign_tab.cards["env"].enabled_check.setChecked(True)
    want = {k: v for k, v in engine.tracker_configs.items()}
    win.close()

    win2, engine2, _ = _make_window(tmp_path, engine=Engine())
    for name in TRACKERS:
        assert engine2.tracker_configs[name] == want[name], name
    assert engine2.tracker_configs["aaa"].enabled and engine2.tracker_configs["aaa"].channel == 4
    assert win2.tracker_meters["aaa"].enabled and win2.tracker_meters["aaa"].cc == 20
    assert not win2.tracker_meters["ooo"].enabled
    c2 = win2.assign_tab.cards["aaa"]
    assert (c2.cc_spin.value(), c2.channel_spin.value(), c2.in_min_spin.value(), c2.in_max_spin.value(),
            c2.out_min_spin.value(), c2.out_max_spin.value(), c2.smooth_spin.value()) == (20, 5, 30, 85, 10, 100, 80)
    assert c2.invert_check.isChecked() and c2.enabled_check.isChecked()
    assert win2.assign_tab.cards["env"].in_min_spin.value() == -65
    assert win2._ui_error == ""
    win2.close()
    win.deleteLater()
    win2.deleteLater()


@pytest.mark.parametrize("bad", ["{not json", "[1, 2, 3]", '{"trackers": {"aaa": {"cc": "loud"}}}'])
def test_bad_tracker_settings_are_ignored(qapp, tmp_path, bad):
    s = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    s.setValue("tracker_settings", bad)
    s.sync()
    del s
    win, engine, _ = _make_window(tmp_path)
    assert "tracker settings ignored" in win._ui_error
    for name in TRACKERS:                                       # back to the defaults
        assert engine.tracker_configs[name] == DEFAULT_CONFIGS[name], name
        assert win.assign_tab.cards[name].cc_spin.value() == DEFAULT_CONFIGS[name].cc
    win.grab()
    win.close()
    win.deleteLater()


# -- chords ------------------------------------------------------------

from dataclasses import replace as _dc_replace  # noqa: E402

from voxmidi.audio.analyzer import KeySettings  # noqa: E402
from voxmidi.chords.theory import parse_chord  # noqa: E402
from voxmidi.chords.voicing import Voicing  # noqa: E402
from voxmidi.ui.chords_tab import NO_CHORD, SUGGEST_HINT, ChordsTab  # noqa: E402


def _chords_window(tmp_path, key=(0, "Major"), engine=None):
    win, engine, settings = _make_window(tmp_path, engine=engine)
    engine.set_key(KeySettings(*key))
    win._sync_chords(engine.snapshot())
    return win, engine, settings


def _type(row, text):
    edit = row.combo.lineEdit()
    edit.clear()
    QTest.keyClicks(edit, text)
    QTest.keyClick(edit, Qt.Key.Key_Return)


def _row_chords(win):
    return [(r.note_label.text(), r.chord_label.text()) for _, r in sorted(win.chords_tab.rows.items())]


def test_chords_tab_is_fifth_and_controls_reach_engine(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    assert win.tabs.count() == 5 and win.tabs.tabText(4) == "Chords"
    assert win.tabs.widget(4) is win.chords_scroll and isinstance(win.chords_tab, ChordsTab)
    t = win.chords_tab
    assert not t.chords_check.isChecked() and not engine.chord_player.enabled
    assert t.channel_spin.value() == 2 and t.channel_spin.locale().name() == "C"
    assert win.assign_tab.chord_spin.isEnabled() and win.assign_tab.chord_spin.value() == 2
    assert [t.preset_combo.itemText(i) for i in range(t.preset_combo.count())][0] == "Triads"

    t.chords_check.setChecked(True)
    assert engine.chord_player.enabled and engine.snapshot().chords_enabled
    assert win.chords_check.isChecked()                          # Play tab follows
    t.channel_spin.setValue(5)
    assert engine.config.chord_channel == 4 and win.assign_tab.chord_spin.value() == 5
    assert engine.snapshot().chord_channel == 4
    win.assign_tab.chord_spin.setValue(9)                        # Assign -> Chords tab
    assert t.channel_spin.value() == 9 and engine.config.chord_channel == 8
    t.bend_check.setChecked(True)
    assert engine.chord_player.bend and engine.snapshot().chord_bend and win.chord_bend_check.isChecked()
    t.preset_combo.setCurrentText("Sevenths")
    assert engine.chord_player.map.preset == "Sevenths" and engine.snapshot().chord_preset == "Sevenths"
    assert win.bend_check.isChecked()                            # melody bend is a separate switch
    win.tabs.setCurrentIndex(4)
    win.resize(1000, 700)
    win.grab()
    win.close()
    win.deleteLater()


def test_chord_table_follows_key_and_preset(qapp, tmp_path):
    win, engine, _ = _chords_window(tmp_path)
    t = win.chords_tab
    assert [pc for pc, _ in sorted(t.rows.items())] == [0, 2, 4, 5, 7, 9, 11]
    assert _row_chords(win) == [("C", "C"), ("D", "Dm"), ("E", "Em"), ("F", "F"), ("G", "G"), ("A", "Am"),
                                ("B", "Bdim")]
    t.preset_combo.setCurrentText("Sevenths")
    assert _row_chords(win) == [("C", "Cmaj7"), ("D", "Dm7"), ("E", "Em7"), ("F", "Fmaj7"), ("G", "G7"),
                                ("A", "Am7"), ("B", "Bm7b5")]
    engine.set_key(KeySettings(2, "Natural minor"))              # a key change rebuilds the rows
    win._sync_chords(engine.snapshot())
    assert [n for n, _ in _row_chords(win)] == ["C", "D", "E", "F", "G", "A", "A#"]
    assert dict(_row_chords(win))["D"] == "Dm7"
    win.close()
    win.deleteLater()


def test_chord_picker_overrides_and_resets(qapp, tmp_path):
    win, engine, settings = _chords_window(tmp_path)
    t = win.chords_tab
    ov = engine.chord_player.map.overrides
    g = t.rows[7]
    assert g.combo.itemText(0) == NO_CHORD and 2 <= g.combo.count() <= 11
    assert not g.reset_btn.isEnabled()

    g.combo.setCurrentIndex(2)                                   # pick from the suggestions
    g.combo.activated.emit(2)
    picked = g.combo.itemText(2)
    assert ov[7] == parse_chord(picked)
    assert g.chord_label.text() == picked and g.chord_label.font().bold() and g.reset_btn.isEnabled()
    assert not t.rows[0].chord_label.font().bold()               # presets stay plain

    _type(t.rows[0], "C/E")                                      # typed slash chord
    assert ov[0] == parse_chord("C/E") and ov[0].bass == 4
    assert t.rows[0].chord_label.text() == "C/E"

    before = dict(ov)
    bad = t.rows[2]
    QTest.keyClicks(bad.combo.lineEdit(), "H#zz")
    assert bad.is_invalid()                                      # red border while typing
    assert "border" in bad.combo.lineEdit().styleSheet() and bad.combo.toolTip().startswith("Not a chord")
    QTest.keyClick(bad.combo.lineEdit(), Qt.Key.Key_Return)
    assert 2 not in ov and dict(ov) == before and bad.is_invalid()   # nothing sent
    bad.combo.lineEdit().clear()
    QTest.keyClicks(bad.combo.lineEdit(), "Dm7")
    assert not bad.is_invalid() and bad.combo.lineEdit().styleSheet() == ""
    QTest.keyClick(bad.combo.lineEdit(), Qt.Key.Key_Return)
    assert ov[2] == parse_chord("Dm7")

    t.rows[4].combo.activated.emit(0)                            # "No chord"
    assert 4 in ov and ov[4] is None and t.rows[4].chord_label.text() == "-"
    assert (4, None) in engine.snapshot().chord_overrides

    t.rows[0].reset_btn.click()                                  # row Reset
    assert 0 not in ov and t.rows[0].chord_label.text() == "C" and 7 in ov
    assert settings.value("chord_settings", type=str)            # saved on change
    t.reset_all_btn.click()
    assert dict(ov) == {} and engine.snapshot().chord_overrides == ()
    assert _row_chords(win)[4] == ("G", "G")
    win.close()
    win.deleteLater()


def test_voicing_controls_reach_engine(qapp, tmp_path):
    win, engine, _ = _chords_window(tmp_path)
    t = win.chords_tab
    assert engine.chord_player.voicing == Voicing(shift=-1)
    assert t.follow_check.isChecked() and t.shift_spin.value() == -1   # the controls show the engine's voicing
    assert (t.shift_spin.minimum(), t.shift_spin.maximum()) == (-2, 2) and t.shift_spin.locale().name() == "C"
    assert [t.inversion_combo.itemText(i) for i in range(4)] == ["Root", "1st", "2nd", "3rd"]
    assert [t.spread_combo.itemText(i) for i in range(3)] == ["Close", "Open", "Wide"]
    t.follow_check.setChecked(False)
    assert engine.chord_player.voicing.follow is False
    t.shift_spin.setValue(2)
    t.inversion_combo.setCurrentIndex(2)
    t.spread_combo.setCurrentIndex(2)
    t.bass_check.setChecked(True)
    assert engine.chord_player.voicing == Voicing(follow=False, shift=2, inversion=2, spread="wide", bass=True)
    assert engine.snapshot().chord_voicing == engine.chord_player.voicing

    # the controls follow the state (after the post-edit hold)
    win._chords_hold_until = 0.0
    win._sync_chords(_dc_replace(engine.snapshot(), chord_voicing=Voicing(follow=True, shift=-2, inversion=1,
                                                                          spread="open", bass=False)))
    assert t.follow_check.isChecked() and t.shift_spin.value() == -2 and t.inversion_combo.currentData() == 1
    assert t.spread_combo.currentData() == "open" and not t.bass_check.isChecked()
    win.close()
    win.deleteLater()


def test_suggest_chords_for_melody(qapp, tmp_path):
    win, engine, _ = _chords_window(tmp_path)
    t = win.chords_tab
    t.suggest_btn.click()                                        # nothing sung yet
    assert not t.hint_label.isHidden()
    assert t.hint_label.text() == SUGGEST_HINT == "Sing a few phrases first (auto key listens to what you sing)."
    assert t.preview_box.isHidden()

    hist = [0.0] * 12
    for pc, w in {0: 0.3, 2: 0.1, 4: 0.2, 5: 0.1, 7: 0.2, 9: 0.1}.items():
        hist[pc] = w
    engine._state = _dc_replace(engine._state, key_histogram=tuple(hist))
    t.suggest_btn.click()
    want = engine.suggest_chords_for_melody()
    assert want and not t.preview_box.isHidden() and t.hint_label.isHidden()
    assert "C" in t.preview_label.text() and engine.chord_player.map.overrides == {}   # not applied yet
    t.cancel_btn.click()
    assert t.preview_box.isHidden() and engine.chord_player.map.overrides == {}
    t.suggest_btn.click()
    t.apply_btn.click()
    assert t.preview_box.isHidden()
    assert engine.chord_player.map.overrides == {pc: c for pc, c in want.items()}
    assert _row_chords(win)[0][1] == want[0].name()
    win.close()
    win.deleteLater()


def test_play_tab_chords_toggle_and_readout(qapp, tmp_path):
    win, engine, _ = _chords_window(tmp_path)
    t = win.chords_tab
    assert win.chord_label.text() == ""                          # chords off: nothing to show
    win.chords_check.setChecked(True)                            # Play -> Chords tab
    assert t.chords_check.isChecked() and engine.chord_player.enabled
    t.chords_check.setChecked(False)                             # Chords tab -> Play
    assert not win.chords_check.isChecked() and not engine.chord_player.enabled
    win.chords_check.setChecked(True)
    win.chord_bend_check.setChecked(True)
    assert t.bend_check.isChecked() and engine.chord_player.bend

    fake = _dc_replace(engine.snapshot(), note=69, current_chord="Am", current_chord_notes=(57, 60, 64))
    win._sync_chords(fake)
    assert win.chord_label.text().startswith("Am") and "A3 C4 E4" in win.chord_label.text()
    assert t.live_label.text() == "Am" and t.live_notes.text() == "A3 C4 E4"
    assert t.rows[9].is_lit() and not t.rows[0].is_lit()
    win._sync_chords(_dc_replace(fake, current_chord=None, current_chord_notes=()))
    assert not t.rows[9].is_lit() and win.chord_label.text() == "Chords on"
    win._apply_state(fake)                                       # the poll path
    assert win.chord_label.text().startswith("Am")
    win.tabs.setCurrentIndex(0)
    win.resize(1000, 700)
    win.grab()
    win.close()
    win.deleteLater()


def test_chord_settings_round_trip(qapp, tmp_path):
    win, engine, settings = _chords_window(tmp_path)
    t = win.chords_tab
    t.chords_check.setChecked(True)
    t.channel_spin.setValue(7)
    t.bend_check.setChecked(True)
    t.preset_combo.setCurrentText("Sus4")
    _type(t.rows[0], "Cmaj7")
    t.rows[4].combo.activated.emit(0)
    t.shift_spin.setValue(1)
    t.spread_combo.setCurrentIndex(1)
    t.bass_check.setChecked(True)
    want = engine.chord_settings()
    win.close()

    win2, engine2, _ = _make_window(tmp_path, engine=Engine())
    assert engine2.chord_settings() == want
    t2 = win2.chords_tab
    assert t2.chords_check.isChecked() and win2.chords_check.isChecked() and win2.chord_bend_check.isChecked()
    assert t2.channel_spin.value() == 7 and win2.assign_tab.chord_spin.value() == 7
    assert t2.bend_check.isChecked() and t2.preset_combo.currentText() == "Sus4"
    assert t2.shift_spin.value() == 1 and t2.spread_combo.currentData() == "open" and t2.bass_check.isChecked()
    assert engine2.chord_player.map.overrides[0] == parse_chord("Cmaj7")
    assert engine2.chord_player.map.overrides[4] is None
    assert win2._ui_error == ""
    win2.close()
    win.deleteLater()
    win2.deleteLater()


@pytest.mark.parametrize("bad", ["{not json", "[1, 2, 3]", '{"voicing": {"spread": "sideways"}}',
                                 '{"channel": "loud"}'])
def test_bad_chord_settings_are_ignored(qapp, tmp_path, bad):
    s = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    s.setValue("chord_settings", bad)
    s.sync()
    del s
    win, engine, _ = _make_window(tmp_path)
    assert "chord settings ignored" in win._ui_error
    assert not engine.chord_player.enabled and engine.chord_player.map.preset == "Triads"
    assert engine.chord_player.voicing == Voicing(shift=-1)
    assert not win.chords_tab.chords_check.isChecked() and win.chords_tab.channel_spin.value() == 2
    win.grab()
    win.close()
    win.deleteLater()


# -- setup wizard, settings, profiles, built-in sound, Notes mode --------------------------------

import json  # noqa: E402
import types  # noqa: E402

from voxmidi.app import apply_ui_scale_env, read_ui_scale  # noqa: E402
from voxmidi.profiles import ProfileStore, _filename  # noqa: E402
from voxmidi.ui.workspace import DETECTION_MS, latency_text  # noqa: E402
from voxmidi.ui.settings_dialog import SettingsDialog  # noqa: E402
from voxmidi.ui.wizard import (PAGE_DEVICES, PAGE_NOISE, PAGE_RANGE, PAGE_SUMMARY, PAGE_VOWELS,  # noqa: E402
                               SetupWizard, hz_text)


class RunEngine(Engine):
    """A real Engine that pretends to run: start/stop never touch an audio device and commands apply at once."""

    def __init__(self):
        super().__init__()
        self._fake_running = False
        self.start_log = []

    @property
    def running(self):
        return self._fake_running

    def start(self):
        self.start_log.append(self.config.device)
        self._fake_running = True

    def stop(self):
        self._fake_running = False

    def _call(self, fn):
        fn()


def _quiet(win):
    """Replace every modal dialog with a recorder; returns the log of what would have been shown."""
    shown = []
    win._message = lambda title, text, kind="info": shown.append((title, text))
    win._confirm = lambda title, text: (shown.append((title, text)) or True)
    return shown


def _wizard(tmp_path, engine=None, **kw):
    win, engine, settings = _make_window(tmp_path, engine=engine or RunEngine(), **kw)
    shown = _quiet(win)
    wiz = SetupWizard(win, autostart_timer=False)
    wiz.restart()
    return win, engine, wiz, shown


def _st(**kw):
    kw.setdefault("running", True)
    return EngineState(**kw)


def _set_state(engine, **kw):
    st = _st(**kw)
    engine.snapshot = lambda: st


def _finish(win, wiz):
    wiz.deleteLater()
    win.close()
    win.deleteLater()


def test_wizard_walks_every_page_and_apply_calls_apply_calibration_once(qapp, tmp_path):
    win, engine, wiz, shown = _wizard(tmp_path)
    started, applied, vowels = [], [], []
    engine.start_measure = lambda kind, seconds=3.0: started.append((kind, seconds))
    engine.calibrate_vowel = lambda v, seconds=2.0: vowels.append((v, seconds))
    rec = {"gate_db": -52.0, "input_gain_db": 9.5, "fmin": 83.0, "fmax": 740.0,
           "warnings": ["Your voice arrives very quietly."]}
    engine.calibration_recommendation = lambda: dict(rec)
    engine.apply_calibration = lambda r=None: applied.append(r) or r

    # -- devices: the audio starts on the chosen microphone when Next is pressed
    assert wiz.currentId() == PAGE_DEVICES
    dp = wiz.devices_page
    assert dp.input_combo.count() == 2 and "[WASAPI]" in dp.input_combo.itemText(0)
    assert "dynamic microphone" in dp.mic_tip.text()
    assert not dp.banner.isHidden()           # no MIDI ports: the loopMIDI instructions show
    assert not dp.output_combo.isEnabled()    # built-in sounds off: no output choice yet
    dp.sound_check.setChecked(True)
    assert dp.output_combo.isEnabled() and dp.output_combo.count() == 3
    dp.output_combo.setCurrentIndex(1)
    wiz.next()
    assert wiz.currentId() == PAGE_NOISE and engine.running and engine.start_log == [3]
    assert win.run_btn.text() == "Stop"

    # -- room noise
    nm = wiz.noise_page.measure
    assert not wiz.noise_page.isComplete()
    nm.button.click()
    assert started == [("noise", 3.0)] and nm.state == "waiting" and not nm.button.isEnabled()
    _set_state(engine, measuring="noise", measure_progress=0.5)
    wiz.poll()
    assert nm.state == "running" and nm.bar.value() == 50
    _set_state(engine, measurements=(("noise", {"floor_db": -62.0, "peak_db": -55.0}),))
    wiz.poll()
    assert nm.state == "done" and wiz.noise_page.isComplete()
    assert "-62 dB" in nm.result_label.text() and nm.button.text() == "Retry" and nm.button.isEnabled()
    wiz.next()

    # -- range: LOW first, HIGH after it; nothing heard is reported, Retry works
    assert wiz.currentId() == PAGE_RANGE
    rp = wiz.range_page
    assert rp.low.button.isEnabled() and not rp.high.button.isEnabled() and not rp.isComplete()
    rp.low.button.click()
    assert started[-1] == ("low", 3.0)
    _set_state(engine, measuring="low", measure_progress=0.9)
    wiz.poll()
    _set_state(engine, measurements=(("low", {"hz": 0.0, "level_db": -120.0, "frames": 0}),))
    wiz.poll()
    assert "Nothing was heard" in rp.low.result_label.text() and rp.low.button.text() == "Retry"
    rp.low.button.click()
    assert started[-1] == ("low", 3.0)
    _set_state(engine, measuring="low", measure_progress=0.1)
    wiz.poll()
    _set_state(engine, measurements=(("low", {"hz": 98.0, "level_db": -30.0, "frames": 120}),))
    wiz.poll()
    assert "98 Hz (G2)" in rp.low.result_label.text() and hz_text(98.0) == "98 Hz (G2)"
    assert rp.high.button.isEnabled() and not rp.isComplete()
    rp.high.button.click()
    assert started[-1] == ("high", 3.0)
    _set_state(engine, measuring="high", measure_progress=0.5)
    wiz.poll()
    assert not rp.low.button.isEnabled()      # one measurement at a time
    _set_state(engine, measurements=(("high", {"hz": 523.0, "level_db": -28.0, "frames": 90}),
                                     ("low", {"hz": 98.0, "level_db": -30.0, "frames": 120})))
    wiz.poll()
    assert "523 Hz (C5)" in rp.high.result_label.text() and rp.isComplete()
    img = _render_rect(wiz, 660, 520)
    assert _image_is_not_blank(img)
    wiz.next()

    # -- vowels are optional: Skip moves on, a vowel can be recorded
    assert wiz.currentId() == PAGE_VOWELS
    vp = wiz.vowels_page
    vp.rows["aaa"][0].click()
    assert vowels == [("aaa", 2.0)]
    _set_state(engine, calibrating="aaa", calibration_message="Sing 'aaa' steadily...")
    wiz.poll()
    assert "steadily" in vp.rows["aaa"][1].text() and not vp.rows["ooo"][0].isEnabled()
    _set_state(engine, vowels_calibrated=("aaa",), calibration_message="'aaa' calibrated from 90 frames.")
    wiz.poll()
    assert "90 frames" in vp.rows["aaa"][1].text() and vp.rows["ooo"][0].isEnabled()
    wiz.skip_btn.click()

    # -- summary shows the recommendation; nothing has been applied yet
    assert wiz.currentId() == PAGE_SUMMARY
    sp = wiz.summary_page
    assert "-52 dB" in sp.gate_label.text() and "+9.5 dB" in sp.gain_label.text()
    assert "83 Hz (E2)" in sp.low_label.text() and "740 Hz (F#5)" in sp.high_label.text()
    assert "very quietly" in sp.warn_label.text()
    assert applied == [] and engine.config.fmin == 70.0
    img = _render_rect(wiz, 660, 520)
    assert _image_is_not_blank(img)

    wiz.accept()
    assert applied == [rec] and wiz.applied                     # exactly one apply_calibration call
    assert engine.sound_calls == [(True, 11)] and win.sound_check.isChecked() and win._output_device == 11
    assert win.settings.value("setup_done", False, type=bool)
    _finish(win, wiz)


def test_wizard_cancel_changes_nothing_and_restores_the_microphone(qapp, tmp_path):
    win, engine, wiz, shown = _wizard(tmp_path)
    applied, cancelled = [], []
    engine.apply_calibration = lambda r=None: applied.append(r)
    engine.cancel_measure = lambda: cancelled.append(True)
    engine.start_measure = lambda kind, seconds=3.0: None
    engine.calibration_recommendation = lambda: {"gate_db": -40.0, "warnings": []}
    gate_before, port_calls = engine.gate_db, list(engine.port_calls)

    # pick the other microphone, go on, start a measurement, then cancel
    wiz.devices_page.input_combo.setCurrentIndex(1)
    wiz.next()
    assert engine.config.device == 7 and engine.start_log == [7]
    wiz.noise_page.measure.button.click()
    assert wiz.noise_page.measure.state == "waiting"
    wiz.reject()
    assert applied == []                                          # Cancel calls nothing that changes settings
    assert cancelled                                              # the measurement was cancelled
    assert engine.config.device == 3 and engine.start_log == [7, 3]   # back on the original microphone
    assert win.input_combo.currentData() == 3 and engine.gate_db == gate_before
    assert engine.port_calls == port_calls and engine.running
    assert not wiz.applied
    _finish(win, wiz)


def test_wizard_blocks_on_audio_start_failure(qapp, tmp_path):
    win, engine, wiz, shown = _wizard(tmp_path)

    def boom():
        raise RuntimeError("device busy")
    engine.start = boom
    wiz.next()
    assert wiz.currentId() == PAGE_DEVICES                         # stays on the devices page
    assert not wiz.devices_page.error_label.isHidden() and "device busy" in wiz.devices_page.error_label.text()
    _finish(win, wiz)


def test_wizard_measure_start_error_is_shown(qapp, tmp_path):
    win, engine, wiz, shown = _wizard(tmp_path)
    wiz.next()

    def refuse(kind, seconds=3.0):
        raise RuntimeError("press Start first - measuring needs audio")
    engine.start_measure = refuse
    nm = wiz.noise_page.measure
    nm.button.click()
    assert "press Start first" in nm.result_label.text() and nm.state == "idle" and nm.button.isEnabled()
    _finish(win, wiz)


def test_wizard_can_save_a_profile_and_validates_the_name(qapp, tmp_path):
    win, engine, wiz, shown = _wizard(tmp_path)
    engine.calibration_recommendation = lambda: {"gate_db": -45.0, "warnings": []}
    applied = []
    engine.apply_calibration = lambda r=None: (applied.append(r), engine.set_gate_db(r["gate_db"]))
    wiz.restart()
    wiz.next()
    # jump straight to the summary page (the earlier pages are covered by the walk-through test)
    wiz.summary_page.initializePage()
    wiz.summary_page.save_check.setChecked(True)
    assert wiz.summary_page.validatePage() is False               # ticked but no name
    assert not wiz.summary_page.error_label.isHidden()
    wiz.summary_page.name_edit.setText("My voice")
    assert wiz.summary_page.validatePage() is True
    wiz.accept()
    assert applied and win.profile_names() == ["My voice"]
    assert win._current_profile == "My voice" and "My voice" in win.profile_btn.text()
    prof = ProfileStore(tmp_path / "profiles").load("My voice")
    assert prof["performance"]["gate_db"] == -45.0                # saved AFTER the calibration was applied
    assert win.gate_slider.value() == -45                         # the main window follows the engine
    # a second wizard may not silently overwrite it
    assert "already exists" in win.setup_check_profile_name("My voice")
    _finish(win, wiz)


def test_first_launch_flag_logic(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    shown = _quiet(win)
    runs = []
    win.run_setup_wizard = lambda: runs.append(True) or True
    assert win.needs_first_setup()
    assert win.maybe_run_first_setup() is True and runs == [True]
    assert not win.needs_first_setup() and settings.value("setup_done", False, type=bool) is True
    assert win.maybe_run_first_setup() is False and runs == [True]   # only once
    win.run_startup_tasks()
    assert runs == [True]
    win.close()
    # a later window with the same settings does not show it either
    win2, _, _ = _make_window(tmp_path)
    win2.run_setup_wizard = lambda: runs.append("again")
    win2.run_startup_tasks()
    assert runs == [True]
    # "Run setup again" in the gear menu opens it on demand
    win2.act_setup.trigger()
    assert runs == [True, "again"]
    win2.close()
    win.deleteLater()
    win2.deleteLater()


def test_gear_menu_has_settings_setup_profiles_about(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    shown = _quiet(win)
    texts = [a.text() for a in win.gear_menu.actions() if not a.isSeparator()]
    assert texts == ["Settings...", "Run setup again", "Switch to the light theme", "Profiles", "Recent takes", "About"]
    win.act_about.trigger()
    assert shown and "VoxMIDI" in shown[-1][1]
    opened = []
    win.open_settings = lambda: opened.append(True)
    win.act_settings.trigger()
    assert opened == [True]
    assert win.profile_btn.text() == "Profile: (none)"
    win.grab()
    win.close()
    win.deleteLater()


# -- settings dialog -----------------------------------------------------------------

def _settings(tmp_path, engine=None):
    win, engine, settings = _make_window(tmp_path, engine=engine)
    shown = _quiet(win)
    dlg = SettingsDialog(win, autostart_timer=False)
    return win, engine, settings, dlg, shown


def test_settings_scale_is_saved_and_offers_a_restart(qapp, tmp_path):
    win, engine, settings, dlg, shown = _settings(tmp_path)
    restarts = []
    win.restart_app = lambda: restarts.append(True)
    assert dlg.scale_spin.value() == 100 and dlg.scale_spin.locale().name() == "C"
    dlg.scale_spin.setValue(150)
    assert settings.value("ui_scale", type=int) == 150 and win.ui_scale_pending()
    assert "restart" in dlg.scale_note.text().lower()
    dlg.close()
    dlg.done(0)
    assert any("restart" in text.lower() for _, text in shown) and restarts == [True]   # confirm said yes
    win.close()
    win.deleteLater()
    dlg.deleteLater()

    # No change -> no question
    win2, _, settings2, dlg2, shown2 = _settings(tmp_path)   # the 150 is now "applied" (as after a restart)
    win2.restart_app = lambda: restarts.append("never")
    dlg2.done(0)
    assert restarts == [True] and not shown2
    win2.close()
    win2.deleteLater()
    dlg2.deleteLater()


def test_ui_scale_env_is_set_before_the_app_exists(qapp, tmp_path):
    s = QSettings(str(tmp_path / "scale.ini"), QSettings.Format.IniFormat)
    env = {}
    assert read_ui_scale(s) == 100 and apply_ui_scale_env(env, s) == 1.0 and "QT_SCALE_FACTOR" not in env
    s.setValue("ui_scale", 150)
    assert apply_ui_scale_env(env, s) == 1.5 and env["QT_SCALE_FACTOR"] == "1.50"
    # out-of-range values are clamped, a user-set QT_SCALE_FACTOR wins
    s.setValue("ui_scale", 999)
    assert read_ui_scale(s) == 200
    s.setValue("ui_scale", 5)
    assert read_ui_scale(s) == 100
    env2 = {"QT_SCALE_FACTOR": "1.25"}
    s.setValue("ui_scale", 175)
    assert apply_ui_scale_env(env2, s) == 1.25 and env2["QT_SCALE_FACTOR"] == "1.25"


def _purge_widgets(qapp):
    """Free the windows earlier tests left behind: a theme change repolishes every widget in the process."""
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gc.collect()
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_settings_theme_switch_applies_live(qapp, tmp_path):
    _purge_widgets(qapp)
    _theme.apply_theme(qapp, "Dark")
    win, engine, settings, dlg, shown = _settings(tmp_path)
    try:
        assert dlg.theme_combo.currentText() == "Dark"
        dark_win = qapp.palette().window().color().name()
        dark_sheet = win.key_label.styleSheet()
        assert _theme.tok("text", "Dark") in dark_sheet                         # the dark text token
        dlg.theme_combo.setCurrentIndex(dlg.theme_combo.findData("Light"))
        assert settings.value("theme", type=str) == "Light"
        assert qapp.palette().window().color().name() != dark_win
        assert qapp.palette().window().color().lightness() > 200
        light_sheet = win.key_label.styleSheet()
        assert _theme.tok("text", "Dark") not in light_sheet and _theme.tok("text", "Light") in light_sheet  # re-coloured
        win.grab()
        dlg.theme_combo.setCurrentIndex(dlg.theme_combo.findData("Dark"))
        assert qapp.palette().window().color().name() == dark_win and win.key_label.styleSheet() == dark_sheet
        assert settings.value("theme", type=str) == "Dark"
    finally:
        _theme.apply_theme(qapp, "Dark")
        win.close()
        win.deleteLater()
        dlg.deleteLater()


def test_theme_remap_fills_in_the_token_placeholders_of_the_live_theme(qapp):
    css = ("QLabel { background:" + _theme.WARN_BG + "; border:1px solid " + _theme.WARN_LINE + "; color:" + _theme.TEXT
           + "; }")
    assert _theme.PANEL == "@panel@" and _theme.PRIMARY == "@primary@"
    dark, light = _theme.build_tokens("Dark", "Scarlet"), _theme.build_tokens("Light", "Scarlet")
    out = _theme.remap(css, "Light")
    assert light["warn_bg"] in out and light["warn_line"] in out and light["text"] in out and "@" not in out
    assert _theme.remap(f"color:{_theme.PRIMARY};", "Light") == f"color:{light['primary']};"
    assert _theme.remap("background:#ffffff; color:@muted@;", "Light").startswith("background:#ffffff")   # plain hex stays
    assert _theme.remap(f"color:{_theme.MUTED};", "Dark") == f"color:{dark['muted']};"
    assert _theme.remap("color:@no_such_token@;", "Dark") == "color:@no_such_token@;"                   # unknown: untouched
    assert _theme.remap("", "Light") == ""


def test_settings_buffer_size_reaches_engine_and_restarts_a_running_engine(qapp, tmp_path):
    win, engine, settings, dlg, shown = _settings(tmp_path, RunEngine())
    assert dlg.buffer_combo.currentData() == 128
    dlg.buffer_combo.setCurrentIndex(dlg.buffer_combo.findData(256))
    assert engine.config.blocksize == 256 and settings.value("blocksize", type=int) == 256
    assert engine.start_log == []                         # stopped: nothing to restart
    engine.start()
    dlg.buffer_combo.setCurrentIndex(dlg.buffer_combo.findData(64))
    assert engine.config.blocksize == 64 and len(engine.start_log) == 2 and engine.running   # restarted
    win.close()
    # restored by the next window
    win2, engine2, _ = _make_window(tmp_path)
    assert engine2.config.blocksize == 64
    win2.close()
    win.deleteLater()
    win2.deleteLater()
    dlg.deleteLater()


def test_settings_range_and_gain_reach_engine_and_bad_input_is_shown(qapp, tmp_path):
    win, engine, settings, dlg, shown = _settings(tmp_path)
    dlg.fmin_spin.setValue(100)
    dlg.fmax_spin.setValue(800)
    dlg.range_btn.click()
    assert (engine.config.fmin, engine.config.fmax) == (100.0, 800.0) and dlg.range_label.text() == "Applied."
    dlg.gain_spin.setValue(6.5)
    assert engine.config.input_gain_db == 6.5 and engine.snapshot().input_gain_db == 6.5
    assert settings.value("fmin", type=float) == 100.0 and settings.value("input_gain_db", type=float) == 6.5

    # a range the engine refuses: shown, engine untouched, nothing raised
    dlg.fmin_spin.setValue(300)
    dlg.fmax_spin.setValue(500)
    dlg.range_btn.click()
    assert "pitch range" in dlg.range_label.text() and (engine.config.fmin, engine.config.fmax) == (100.0, 800.0)
    assert "pitch range" in win._ui_error
    # a gain the engine refuses (not finite) is shown too
    assert "input gain" in win.apply_input_gain(float("nan"))
    assert engine.config.input_gain_db == 6.5
    win.close()

    win2, engine2, _ = _make_window(tmp_path)           # restored at start-up
    assert (engine2.config.fmin, engine2.config.fmax, engine2.config.input_gain_db) == (100.0, 800.0, 6.5)
    win2.close()
    win.deleteLater()
    win2.deleteLater()
    dlg.deleteLater()


def test_settings_devices_are_the_same_choices_as_the_top_row(qapp, tmp_path):
    win, engine, settings, dlg, shown = _settings(tmp_path)
    assert dlg.input_combo.count() == 2
    dlg.input_combo.setCurrentIndex(1)
    assert win.input_combo.currentData() == 7 and engine.config.device == 7
    dlg.exclusive_check.setChecked(True)
    assert win.exclusive_check.isChecked() and engine.config.exclusive
    assert dlg.output_combo.count() == 3 and dlg.output_combo.itemText(0) == "System default"
    win.close()
    win.deleteLater()
    dlg.deleteLater()


def test_latency_readout(qapp, tmp_path):
    assert DETECTION_MS == ((155, 27), (262, 21), (440, 19))
    stopped = latency_text(EngineState(), False)
    assert "Start the audio" in stopped and "155 Hz 27 ms, 262 Hz 21 ms, 440 Hz 19 ms" in stopped
    text = latency_text(EngineState(running=True, stream_latency_ms=10.0, dispatch_ms=0.2), True)
    assert "Input buffer 10.0 ms + detection ~21 ms = ~31 ms" in text and "measured offline" in text
    win, engine, settings, dlg, shown = _settings(tmp_path, RunEngine())
    engine.start()
    engine.snapshot = lambda: EngineState(running=True, stream_latency_ms=22.0, dispatch_ms=0.3)
    dlg.refresh_latency()
    assert "Input buffer 22.0 ms" in dlg.latency_label.text()
    dlg.grab()
    win.close()
    win.deleteLater()
    dlg.deleteLater()


# -- built-in sound ----------------------------------------------------------------------

def test_play_tab_sound_toggle_volume_and_error(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    shown = _quiet(win)
    calls = []
    engine.set_sound_enabled = lambda on, device=None: calls.append(("enable", on, device))
    engine.set_sound_presets = lambda melody=None, chords=None: calls.append(("presets", melody, chords))
    engine.set_sound_volume = lambda v: calls.append(("volume", v))
    assert not win.sound_check.isChecked() and win.sound_volume.value() == 70

    win.sound_check.setChecked(True)
    assert calls[0] == ("enable", True, None)
    assert ("presets", "Lead", "Pad") in calls and ("volume", 0.7) in calls     # our settings go into the new engine
    assert win.sound_status.text() == "on"
    win.sound_volume.setValue(110)
    assert calls[-1] == ("volume", 1.1) and win.sound_volume.valueText() == "Volume 110%"
    win.sound_check.setChecked(False)
    assert calls[-1] == ("enable", False, None) or ("enable", False, None) in calls
    assert settings.value("sound_enabled", type=bool) is False and settings.value("sound_prefs", type=str)

    # an output that cannot be opened: the box goes back, the error is shown, nothing raised
    def refuse(on, device=None):
        raise RuntimeError("built-in audio could not start: no output device")
    engine.set_sound_enabled = refuse
    win.sound_check.setChecked(True)
    assert not win.sound_check.isChecked() and "no output device" in win._ui_error
    win.grab()
    win.close()
    win.deleteLater()


def test_sound_output_device_and_restore(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    _quiet(win)
    calls = []
    engine.set_sound_enabled = lambda on, device=None: calls.append((on, device))
    engine.set_sound_presets = lambda melody=None, chords=None: None
    win.set_output_device(12)
    assert calls == []                                      # sound is off: nothing opens
    win.sound_check.setChecked(True)
    assert calls == [(True, 12)]
    win.set_output_device(11)                               # on: re-opens on the new output
    assert calls[-1] == (True, 11)
    win.close()
    assert settings.value("sound_output", type=str) == "Fake Speakers  [WASAPI]"

    win2, engine2, _ = _make_window(tmp_path)
    _quiet(win2)
    c2 = []
    engine2.set_sound_enabled = lambda on, device=None: c2.append((on, device))
    engine2.set_sound_presets = lambda melody=None, chords=None: None
    assert win2.sound_check.isChecked() and win2._output_device == 11 and c2 == []   # remembered, not opened yet
    win2.mark_setup_done()                                  # (the first-launch wizard is its own test)
    win2.run_startup_tasks()                                # ... but opened once the app is up
    assert (True, 11) in c2
    win2.close()
    win.deleteLater()
    win2.deleteLater()


def test_sound_presets_and_parts_in_settings(qapp, tmp_path):
    win, engine, settings, dlg, shown = _settings(tmp_path)
    calls = []
    engine.set_sound_presets = lambda melody=None, chords=None: calls.append((melody, chords))
    engine.sound = types.SimpleNamespace(enabled={"melody": True, "chords": True, "drums": True}, device=None)
    assert dlg.melody_combo.currentText() == "Lead" and dlg.chord_combo.currentText() == "Pad"
    assert dlg.melody_combo.count() >= 3
    dlg.melody_combo.setCurrentIndex(dlg.melody_combo.findData("Bass"))
    assert calls[-1] == ("Bass", None)
    dlg.chord_combo.setCurrentIndex(dlg.chord_combo.findData("Keys"))
    assert calls[-1] == (None, "Keys")
    dlg.part_checks["drums"].setChecked(False)
    assert engine.sound.enabled == {"melody": True, "chords": True, "drums": False}
    dlg.part_checks["chords"].setChecked(False)
    assert engine.sound.enabled["chords"] is False
    saved = json.loads(settings.value("sound_prefs", type=str))
    assert saved["melody"] == "Bass" and saved["chords"] == "Keys" and saved["parts"]["drums"] is False
    win.close()

    win2, engine2, _ = _make_window(tmp_path)
    assert win2._sound_prefs["melody"] == "Bass" and win2._sound_prefs["parts"]["chords"] is False
    win2.close()
    win.deleteLater()
    win2.deleteLater()
    dlg.deleteLater()


def test_settings_sound_toggle_and_failure(qapp, tmp_path):
    win, engine, settings, dlg, shown = _settings(tmp_path)
    assert not dlg.sound_check.isChecked() and dlg.sound_error.isHidden()
    dlg.sound_check.setChecked(True)
    assert engine.sound_calls[-1] == (True, None) and win.sound_check.isChecked()   # the Play-tab box follows
    dlg.output_combo.setCurrentIndex(dlg.output_combo.findData(12))
    assert engine.sound_calls[-1] == (True, 12) and win._output_device == 12         # re-opened on the new output

    def refuse(on, device=None):
        raise RuntimeError("no output device")
    engine.set_sound_enabled = refuse
    dlg.sound_check.setChecked(False)
    dlg.sound_check.setChecked(True)
    assert not dlg.sound_check.isChecked() and not win.sound_check.isChecked()
    assert not dlg.sound_error.isHidden() and "no output device" in dlg.sound_error.text()
    win.close()
    win.deleteLater()
    dlg.deleteLater()


def test_train_tab_output_and_sample_combos_reach_engine(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    tid = engine.add_trigger("Kick", 36)
    win._refresh_trigger_ui()
    card = win._cards[tid]
    seen = []
    real = engine.set_trigger
    engine.set_trigger = lambda t, **kw: (seen.append((t, kw)), real(t, **kw))[1]
    assert card.output_combo.currentData() == "midi" and not card.sample_combo.isEnabled()
    assert card.sample_combo.itemText(0) == "Default for note" and card.sample_combo.count() == 12

    card.output_combo.setCurrentIndex(card.output_combo.findData("both"))
    assert seen[-1] == (tid, {"output": "both"}) and engine.trigger_bank.get(tid).output == "both"
    assert card.sample_combo.isEnabled()
    card.sample_combo.setCurrentIndex(card.sample_combo.findData("snare"))
    assert seen[-1] == (tid, {"sample": "snare"}) and engine.trigger_bank.get(tid).sample == "snare"
    card.output_combo.setCurrentIndex(card.output_combo.findData("sound"))
    assert engine.trigger_bank.get(tid).output == "sound"
    card.sample_combo.setCurrentIndex(0)
    assert seen[-1] == (tid, {"sample": None}) and engine.trigger_bank.get(tid).sample is None

    # saved with the triggers, and the cards follow a reload
    engine.set_trigger(tid, output="both", sample="cowbell")
    win._after_trigger_edit()
    assert win._cards[tid].output_combo.currentData() == "both"
    assert win._cards[tid].sample_combo.currentData() == "cowbell"
    win.grab()
    win.close()
    win2, engine2, _ = _make_window(tmp_path)
    info = engine2.snapshot().triggers[0]
    assert (info.output, info.sample) == ("both", "cowbell")
    c2 = next(iter(win2._cards.values())) if win2._cards else None
    win2._refresh_trigger_ui()
    c2 = next(iter(win2._cards.values()))
    assert c2.output_combo.currentData() == "both" and c2.sample_combo.currentData() == "cowbell"
    win2.close()
    win.deleteLater()
    win2.deleteLater()


# -- profiles --------------------------------------------------------------------------------

def _prof_window(tmp_path):
    win, engine, settings = _make_window(tmp_path)
    shown = _quiet(win)
    return win, engine, settings, shown


def _configure_a(win, engine):
    win.gate_slider.setValue(-40)
    win.octave_spin.setValue(2)
    win.stickiness_slider.setValue(80)
    win.bend_mode_combo.setCurrentIndex(1)
    win.bend_range_spin.setValue(7)
    win.channel_spin.setValue(5)
    win.root_combo.setCurrentIndex(2)
    win.scale_combo.setCurrentText("Natural minor")
    win.chords_check.setChecked(True)
    tid = engine.add_trigger("Kick", 36)
    engine.set_trigger(tid, output="both", sample="kick")
    win._after_trigger_edit()
    engine.set_input_gain_db(4.0)
    engine.set_pitch_range(90.0, 900.0)
    engine.set_tracker("aaa", cc=21, enabled=True)
    engine.set_chord_preset("Sus4")
    win._sync_tracker_widgets()


def _configure_b(win, engine):
    win.gate_slider.setValue(-60)
    win.octave_spin.setValue(-1)
    win.stickiness_slider.setValue(10)
    win.bend_mode_combo.setCurrentIndex(0)
    win.bend_range_spin.setValue(3)
    win.channel_spin.setValue(2)
    win.root_combo.setCurrentIndex(9)
    win.scale_combo.setCurrentText("Major")
    win.chords_check.setChecked(False)
    for t in list(engine.snapshot().triggers):
        engine.remove_trigger(t.id)
    win._after_trigger_edit()
    engine.set_input_gain_db(0.0)
    engine.set_pitch_range(70.0, 2500.0)
    engine.set_tracker("aaa", cc=74, enabled=False)
    engine.set_chord_preset("Triads")
    win._sync_tracker_widgets()


def test_profile_save_list_load_and_every_tab_follows(qapp, tmp_path):
    win, engine, settings, shown = _prof_window(tmp_path)
    store = ProfileStore(tmp_path / "profiles")
    assert win.profile_names() == [] and win.profile_btn.text() == "Profile: (none)"
    _configure_a(win, engine)
    assert win.profile_save_as("Singer A") is True
    assert win.profile_names() == ["Singer A"] and win._current_profile == "Singer A"
    assert win.profile_btn.text() == "Profile: Singer A" and store.last_used() == "Singer A"
    _configure_b(win, engine)
    assert win.profile_save_as("Singer B") is True
    assert win.profile_names() == ["Singer A", "Singer B"] and win._current_profile == "Singer B"
    assert engine.gate_db == -60.0 and not win._cards

    # Save with a current profile overwrites it silently
    assert win.profile_save() is True

    # load A: the engine changes and every tab shows it
    assert win.profile_load("Singer A") is True
    assert win._current_profile == "Singer A" and store.last_used() == "Singer A"
    assert engine.gate_db == -40.0 and engine.octave == 2 and engine.stickiness == 0.8
    assert engine.bend == (True, "trubend", 7) and engine.config.melody_channel == 4
    assert (engine.config.input_gain_db, engine.config.fmin, engine.config.fmax) == (4.0, 90.0, 900.0)
    assert engine.key.root == 2 and engine.key.scale == "Natural minor" and engine.auto_key is False
    assert win.gate_slider.value() == -40 and win.gate_slider.valueText() == "-40 dB"
    assert win.octave_spin.value() == 2 and win.stickiness_slider.value() == 80 and win.stickiness_slider.valueText() == "80%"
    assert win.bend_mode_combo.currentData() == "trubend" and win.bend_range_spin.value() == 7
    assert win.assign_tab.bend_range_spin.value() == 7 and win.assign_tab.bend_mode_combo.currentData() == "trubend"
    assert win.channel_spin.value() == 5 and win.assign_tab.melody_spin.value() == 5
    assert win.root_combo.currentIndex() == 2 and win.scale_combo.currentText() == "Natural minor"
    assert win.key_label.text() == "D Natural minor" and not win.auto_check.isChecked()
    assert win.key_tab.now_label.text() == "D Natural minor"
    assert win.chords_check.isChecked() and win.chords_tab.chords_check.isChecked()
    assert win.assign_tab.cards["aaa"].cc_spin.value() == 21 and win.tracker_meters["aaa"].cc == 21
    assert win.tracker_meters["aaa"].enabled and win.assign_tab.cards["aaa"].enabled_check.isChecked()
    assert win.chords_tab.preset_combo.currentText() == "Sus4"
    assert len(win._cards) == 1 and len(win._pads) == 1
    card = next(iter(win._cards.values()))
    assert card.name_edit.text() == "Kick" and card.output_combo.currentData() == "both"
    assert card.sample_combo.currentData() == "kick"
    # and the load was written to the app's own settings (a restart keeps it)
    assert settings.value("gate_db", type=int) == -40 and settings.value("fmin", type=float) == 90.0
    assert settings.value("current_profile", type=str) == "Singer A"

    # load B again
    assert win.profile_load("Singer B")
    assert win.gate_slider.value() == -60 and win.octave_spin.value() == -1 and not win._cards
    assert not win.chords_check.isChecked() and win.key_label.text() == "A Major"
    assert win.assign_tab.cards["aaa"].cc_spin.value() == 74 and not win.tracker_meters["aaa"].enabled
    assert win.chords_tab.preset_combo.currentText() == "Triads"
    win.grab()
    win.close()
    win.deleteLater()


def test_profile_rename_delete_import_export(qapp, tmp_path):
    win, engine, settings, shown = _prof_window(tmp_path)
    store = ProfileStore(tmp_path / "profiles")
    _configure_a(win, engine)
    win.profile_save_as("One")
    win.profile_save_as("Two")
    assert win._current_profile == "Two"

    # rename the current profile: the name follows
    assert win.profile_rename("Two", "Three") is True
    assert win.profile_names() == ["One", "Three"] and win._current_profile == "Three"
    assert store.last_used() == "Three"
    # a name that exists is refused with a readable message
    assert win.profile_rename("One", "Three") is False and "already exists" in shown[-1][1]
    assert win.profile_names() == ["One", "Three"]

    # export / import round trip (into a folder the store does not own)
    out = tmp_path / "exported" / "one.json"
    assert win.profile_export("One", str(out)) is True and out.is_file()
    assert json.loads(out.read_text(encoding="utf-8"))["name"] == "One"
    assert win.profile_import(str(out)) == "One (2)"            # a name clash gets a number
    assert win.profile_names() == ["One", "One (2)", "Three"]
    assert win.profile_import(str(tmp_path / "nothing.json")) == ""
    assert "not found" in shown[-1][1]

    # delete asks first and clears the current profile
    win._confirm = lambda t, x: False
    assert win.profile_delete("Three") is False and "Three" in win.profile_names()
    win._confirm = lambda t, x: True
    assert win.profile_delete("Three") is True and win.profile_names() == ["One", "One (2)"]
    assert win._current_profile == "" and win.profile_btn.text() == "Profile: (none)"
    assert win.profile_delete("Three") is False                 # already gone: an error, not a crash

    # the menu lists them
    win._rebuild_profile_menu()
    titles = [a.text() for a in win.profile_menu.actions() if not a.isSeparator()]
    assert titles[:2] == ["Save", "Save as..."] and "Import..." in titles and "Load" in titles
    load_menu = next(a for a in win.profile_menu.actions() if a.text() == "Load").menu()
    assert [a.text() for a in load_menu.actions()] == ["One", "One (2)"]
    load_menu.actions()[0].trigger()
    assert win._current_profile == "One"
    win.close()
    win.deleteLater()


def test_corrupt_profile_shows_the_error_and_changes_nothing(qapp, tmp_path):
    win, engine, settings, shown = _prof_window(tmp_path)
    folder = tmp_path / "profiles"
    folder.mkdir()
    _configure_a(win, engine)
    win.profile_save_as("Good")
    before = engine.performance_settings()
    gate_ui = win.gate_slider.value()

    bad_range = {"schema": 1, "app": "VoxMIDI", "name": "Bad range", "performance": {"fmin": 1.0, "fmax": 10.0}}
    (folder / _filename("Bad range")).write_text(json.dumps(bad_range), encoding="utf-8")
    (folder / _filename("Newer")).write_text(json.dumps({"schema": 99, "app": "VoxMIDI", "name": "Newer"}), encoding="utf-8")
    (folder / _filename("Garbage")).write_text('{"schema": 1, "app": "VoxMIDI", "name": "Garbage", "perfor', encoding="utf-8")

    assert "Good" in win.profile_names()
    for name, needle in (("Bad range", "performance"), ("Newer", "newer"), ("Garbage", "readable")):
        shown.clear()
        assert win.profile_load(name) is False
        assert needle in shown[-1][1].lower() or needle in win._ui_error.lower(), (name, shown, win._ui_error)
        assert engine.performance_settings() == before          # the engine is untouched
        assert win.gate_slider.value() == gate_ui and win._current_profile == "Good"
    # importing a broken file is refused the same way
    assert win.profile_import(str(folder / _filename("Bad range"))) == ""
    assert "performance" in shown[-1][1] and "Bad range (2)" not in win.profile_names()
    win.close()
    win.deleteLater()


def test_offer_last_profile_only_when_none_is_current(qapp, tmp_path):
    win, engine, settings, shown = _prof_window(tmp_path)
    _configure_a(win, engine)
    win.profile_save_as("Mine")
    win.mark_setup_done()
    win.close()

    # same settings: the profile is already current, nothing is asked
    win2, engine2, _ = _make_window(tmp_path)
    asked = _quiet(win2)
    win2.run_startup_tasks()
    assert win2._current_profile == "Mine" and win2.profile_btn.text() == "Profile: Mine" and asked == []
    win2.close()

    # settings reset, profile folder kept: the last profile is offered (and loaded on yes)
    (tmp_path / "s.ini").unlink()
    win3, engine3, settings3 = _make_window(tmp_path)
    asked3 = _quiet(win3)
    settings3.setValue("setup_done", True)
    assert win3._current_profile == "" and engine3.gate_db != -40.0
    win3.run_startup_tasks()
    assert asked3 and "Mine" in asked3[0][1] and win3._current_profile == "Mine" and engine3.gate_db == -40.0
    win3.close()
    win.deleteLater()
    win2.deleteLater()
    win3.deleteLater()


# -- Notes mode --------------------------------------------------------------------------------

def test_notes_mode_start_done_and_cancel(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    calls = []
    engine.start_note_collect = lambda: calls.append("start")
    engine.stop_note_collect = lambda apply_key=True: (calls.append(("stop", apply_key)), (0, 2, 4, 7))[1]
    kp, pp = win.key_tab.notes_panel, win.notes_panel_play
    assert kp.start_btn.text() == "Notes mode" and not kp.start_btn.isHidden() and kp.done_btn.isHidden()

    # needs the audio running
    kp.start_btn.click()
    assert calls == [] and "press start first" in win._ui_error.lower()

    win._engine_running = lambda: True
    kp.start_btn.click()
    assert calls == ["start"] and kp.collecting and pp.collecting
    assert "Sing your melody once" in kp.prompt_label.text() and not kp.done_btn.isHidden()
    assert kp.start_btn.isHidden() and pp.start_btn.isHidden()

    # while listening the notes heard so far and the seconds are shown (both places)
    engine.snapshot = lambda: EngineState(running=True, note_collecting=True, note_collect_pcs=(0, 2, 4),
                                          note_collect_s=3.2)
    win._poll()
    assert kp.heard_label.text() == "Heard: C D E   (3.2 s)" and pp.heard_label.text() == kp.heard_label.text()
    engine.snapshot = lambda: EngineState(running=True, note_collecting=True, note_collect_pcs=(), note_collect_s=0.4)
    win._poll()
    assert "nothing yet" in kp.heard_label.text()

    # Done locks the key to the notes, auto key goes off, the label says which
    pp.done_btn.click()
    assert calls[-1] == ("stop", True)
    assert kp.result_label.text() == "Locked to C D E G" and pp.result_label.text() == "Locked to C D E G"
    assert not kp.collecting and not kp.start_btn.isHidden()
    assert not win.auto_check.isChecked() and win.key_label.text() == "Custom"
    assert win.key_tab.now_label.text() == "Custom: C D E G"
    assert list(win.wheel._mask) == [bool(v) for v in pitch_class_mask(0, "Custom", tuple(p in (0, 2, 4, 7) for p in range(12)))]
    assert win._notes_collecting is False
    assert win.settings.value("key_scale", type=str) == "Custom"

    # Cancel stops without touching the key
    win.engine.snapshot = lambda: EngineState(running=True)
    kp.start_btn.click()
    kp.cancel_btn.click()
    assert calls[-1] == ("stop", False) and not kp.collecting and kp.result_label.isHidden()
    win.grab()
    win.close()
    win.deleteLater()


def test_notes_mode_with_too_few_notes_leaves_the_key_alone(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    engine.start_note_collect = lambda: None
    engine.stop_note_collect = lambda apply_key=True: (5,)
    win._engine_running = lambda: True
    keys = []
    real = engine.set_key
    engine.set_key = lambda k: (keys.append(k), real(k))[1]
    win.key_tab.notes_panel.start_btn.click()
    win.key_tab.notes_panel.done_btn.click()
    assert "Fewer than 2 notes" in win.key_tab.notes_panel.result_label.text() and "F" in win.key_tab.notes_panel.result_label.text()
    assert keys == [] and win.auto_check.isChecked()
    win.close()
    win.deleteLater()


def test_notes_mode_with_the_real_engine_api(qapp, tmp_path):
    """Done -> the real Engine.stop_note_collect locks a Custom scale; the window follows its answer."""
    win, engine, settings = _make_window(tmp_path, engine=RunEngine())
    engine.start()
    kp = win.key_tab.notes_panel
    kp.start_btn.click()
    assert engine._collect is not None and engine.snapshot().note_collecting
    for midi in (60, 64, 67, 60, 64, 67):          # what the analysis thread adds while someone sings C E G
        engine._collect.add(float(midi), 0.3)
    kp.done_btn.click()
    assert kp.result_label.text() == "Locked to C E G"
    assert engine.key.scale == "Custom" and engine.key.custom == tuple(p in (0, 4, 7) for p in range(12))
    assert engine.auto_key is False and not win.auto_check.isChecked()
    assert not engine.snapshot().note_collecting
    win.close()
    win.deleteLater()


# ======================================================================================== look and motion

from voxmidi.ui import motion as _motion  # noqa: E402
from voxmidi.ui.settings_dialog import SettingsDialog as _SettingsDialog  # noqa: E402
from voxmidi.ui.widgets import (ReadoutLabel, SegmentedSwitch, SegmentedTabWidget, SpringSlider,  # noqa: E402
                                ToggleSwitch, Toast)


@pytest.fixture(autouse=True)
def _motion_default():
    """Every test starts (and leaves) with animations on, like a fresh install."""
    _motion.set_reduced(False)
    _motion.set_live(False)
    yield
    _motion.set_reduced(False)
    _motion.set_live(False)


def _wait(qapp, cond, timeout=3.0):
    """Run the event loop until cond() is true (animations and timers need it)."""
    import time as _time
    end = _time.monotonic() + timeout
    while _time.monotonic() < end:
        qapp.processEvents()
        if cond():
            return True
        _time.sleep(0.005)
    return bool(cond())


def _shown(widget, qapp, w=420, h=60):
    widget.resize(w, h)
    widget.show()
    for _ in range(3):
        qapp.processEvents()
    return widget


def test_easing_curves_spring_and_soft(qapp):
    spring, soft = _motion.spring_curve(), _motion.soft_curve()
    assert spring.valueForProgress(0.0) == 0.0 and abs(spring.valueForProgress(1.0) - 1.0) < 1e-6
    assert max(spring.valueForProgress(i / 50) for i in range(51)) > 1.05     # --spring overshoots
    assert max(soft.valueForProgress(i / 50) for i in range(51)) <= 1.0 + 1e-6  # --soft does not


def test_toggle_switch_has_the_qcheckbox_semantics(qapp):
    sw = ToggleSwitch("Pitch on")
    seen = []
    sw.toggled.connect(seen.append)
    assert not sw.isChecked() and sw.text() == "Pitch on" and sw.isCheckable()
    sw.setChecked(True)
    sw.setChecked(True)                                   # no change: no second signal
    assert sw.isChecked() and seen == [True]
    sw.blockSignals(True)
    sw.setChecked(False)                                  # the window's quiet-set pattern
    sw.blockSignals(False)
    assert not sw.isChecked() and seen == [True]
    assert sw._pos.target == 0.0 and sw._pos.value == 0.0   # not on screen: the knob jumped, even with signals blocked
    _shown(sw, qapp)
    sw.toggle()
    assert seen == [True, True] and sw._pos.target == 1.0
    assert sw.minimumSizeHint().width() >= ToggleSwitch.TRACK_W and sw.sizeHint().height() >= ToggleSwitch.TRACK_H
    img = _render_rect(sw, 160, 30)
    assert _image_is_not_blank(img)
    sw.deleteLater()


def test_toggle_switch_knob_springs_and_settles(qapp):
    sw = _shown(ToggleSwitch("x"), qapp)
    sw.setChecked(True)
    assert sw._pos.running and sw._pos.starts == 1
    assert _wait(qapp, lambda: not sw._pos.running)
    assert abs(sw._pos.value - 1.0) < 1e-6 and abs(sw._col.value - 1.0) < 1e-6
    QTest.mouseClick(sw, Qt.MouseButton.LeftButton, pos=QPoint(10, 14))        # a real click turns it off again
    assert not sw.isChecked() and sw._pos.target == 0.0
    sw.deleteLater()


def test_toggle_switch_is_instant_with_reduce_motion(qapp):
    _motion.set_reduced(True)
    sw = _shown(ToggleSwitch("x"), qapp)
    sw.setChecked(True)
    assert sw._pos.value == 1.0 and not sw._pos.running and sw._pos.starts == 0   # no animation was started
    sw.setChecked(False)
    assert sw._pos.value == 0.0 and sw._col.value == 0.0
    sw.deleteLater()


def test_segmented_switch_has_the_qcombobox_semantics(qapp):
    seg = SegmentedSwitch()
    seen = []
    seg.currentIndexChanged.connect(seen.append)
    assert seg.count() == 0 and seg.currentIndex() == -1 and seg.currentData() is None
    seg.addItem("IntelliBend", "intellibend")
    seg.addItem("TruBend", "trubend")
    assert seg.count() == 2 and seg.currentIndex() == 0 and seen == [0]       # the first item is selected, like a combo
    assert seg.currentData() == "intellibend" and seg.currentText() == "IntelliBend"
    assert seg.findData("trubend") == 1 and seg.findData("nope") == -1 and seg.findText("TruBend") == 1
    assert seg.itemText(1) == "TruBend" and seg.itemData(1) == "trubend"
    seg.setCurrentIndex(1)
    seg.setCurrentIndex(1)                                # unchanged: silent
    assert seen == [0, 1] and seg.currentData() == "trubend"
    seg.blockSignals(True)
    seg.setCurrentIndex(0)                                # the quiet-set pattern
    seg.blockSignals(False)
    assert seg.currentIndex() == 0 and seen == [0, 1]
    seg.setCurrentIndex(7)                                # out of range: ignored
    assert seg.currentIndex() == 0
    assert _image_is_not_blank(_render_rect(seg, 240, 36))
    seg.setEnabled(False)
    assert not seg.isEnabled()
    seg.deleteLater()


def test_segmented_switch_pill_slides_and_reacts_to_clicks(qapp):
    seg = SegmentedSwitch(items=[("Close", "close"), ("Open", "open"), ("Wide", "wide")])
    _shown(seg, qapp, 330, 36)
    activated = []
    seg.activated.connect(activated.append)
    before = seg._thumb_rect()
    seg.setCurrentIndex(2)
    assert seg._anim.running and seg._anim.starts == 1
    assert _wait(qapp, lambda: not seg._anim.running)
    after = seg._thumb_rect()
    assert after.x() > before.x() + 50 and abs(after.x() - seg._rects()[2].x()) < 0.5
    r1 = seg._rects()[1]
    QTest.mouseClick(seg, Qt.MouseButton.LeftButton, pos=QPoint(int(r1.center().x()), int(r1.center().y())))
    assert seg.currentIndex() == 1 and seg.currentData() == "open" and activated == [1]
    seg.deleteLater()


def test_segmented_switch_is_instant_with_reduce_motion(qapp):
    _motion.set_reduced(True)
    seg = SegmentedSwitch(items=[("Dark", "Dark"), ("Light", "Light")])
    _shown(seg, qapp, 200, 36)
    seg.setCurrentIndex(1)
    assert not seg._anim.running and seg._anim.value == 1.0 and seg._anim.starts == 0
    assert abs(seg._thumb_rect().x() - seg._rects()[1].x()) < 0.01
    seg.deleteLater()


def test_spring_slider_keeps_the_qslider_api_and_grows_its_knob_while_pressed(qapp):
    sl = SpringSlider(Qt.Orientation.Horizontal)
    sl.setRange(0, 100)
    sl.setValue(50)
    seen = []
    sl.valueChanged.connect(seen.append)
    _shown(sl, qapp, 220, 30)
    sl.setValue(70)
    assert sl.value() == 70 and seen == [70]
    sl.blockSignals(True)
    sl.setValue(20)
    sl.blockSignals(False)
    assert sl.value() == 20 and seen == [70]
    QTest.mousePress(sl, Qt.MouseButton.LeftButton, pos=QPoint(110, 15))
    assert sl.isSliderDown() and sl._knob.target == 1.35 and 40 <= sl.value() <= 60
    QTest.mouseRelease(sl, Qt.MouseButton.LeftButton, pos=QPoint(110, 15))
    assert not sl.isSliderDown() and sl._knob.target == 1.0
    assert _wait(qapp, lambda: not sl._knob.running)
    assert _image_is_not_blank(_render_rect(sl, 220, 30))
    sl.deleteLater()


def test_gate_knob_steps_with_the_keyboard_and_the_wheel_and_reaches_the_engine(qapp, tmp_path):
    from voxmidi.ui.widgets import Knob
    win, engine, _ = _make_window(tmp_path)
    knob = win.gate_slider
    assert isinstance(knob, Knob) and knob.label() == "Gate" and knob.accessibleName() == "Gate"
    v = knob.value()
    QTest.keyClick(knob, Qt.Key.Key_Right)
    assert knob.value() == v + 1 and knob.valueText() == f"{v + 1} dB" and engine.gate_db == float(v + 1)
    QTest.keyClick(knob, Qt.Key.Key_Down)
    QTest.keyClick(knob, Qt.Key.Key_Down)
    assert knob.value() == v - 1 and engine.gate_db == float(v - 1)
    assert knob.accessibleDescription() == f"{v - 1} dB"
    win.close()
    win.deleteLater()


def test_readout_bump_only_runs_on_screen_and_not_with_reduce_motion(qapp):
    lab = ReadoutLabel("5 dB")
    lab.bump()
    assert lab._bump.state() != lab._bump.State.Running          # hidden: nothing animates
    _shown(lab, qapp, 100, 30)
    lab.bump()
    assert lab._bump.state() == lab._bump.State.Running
    assert _wait(qapp, lambda: lab._bump.state() != lab._bump.State.Running)
    _motion.set_reduced(True)
    lab.bump()
    assert lab._bump.state() != lab._bump.State.Running
    lab.deleteLater()


def test_tab_widget_keeps_the_qtabwidget_api(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    tabs = win.tabs
    assert isinstance(tabs, SegmentedTabWidget) and tabs.count() == 5
    assert [tabs.tabText(i) for i in range(5)] == ["Play", "Train", "Key", "Assign", "Chords"]
    assert tabs.currentIndex() == 0 and tabs.currentWidget() is tabs.widget(0)
    got = []
    tabs.currentChanged.connect(got.append)
    tabs.setCurrentWidget(win.train_tab)
    assert tabs.currentIndex() == 1 and got == [1] and tabs.indexOf(win.train_tab) == 1
    tabs.setCurrentIndex(4)
    assert tabs.currentWidget() is win.chords_scroll and got == [1, 4]
    win.grab()
    win.close()
    win.deleteLater()


def test_reduce_motion_setting_is_saved_and_restored(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    assert not win.reduce_motion() and not _motion.reduced()                  # default: motion on
    shown = _quiet(win)
    dlg = _SettingsDialog(win, autostart_timer=False)
    assert not dlg.motion_check.isChecked()
    dlg.motion_check.setChecked(True)                                         # Settings -> Appearance -> Reduce motion
    assert _motion.reduced() and win.reduce_motion() and settings.value("reduce_motion", type=bool) is True
    win.close()
    win2, engine2, _ = _make_window(tmp_path)                                 # same settings file
    assert _motion.reduced() and win2.reduce_motion()
    dlg2 = _SettingsDialog(win2, autostart_timer=False)
    assert dlg2.motion_check.isChecked()
    dlg2.motion_check.setChecked(False)
    assert not _motion.reduced() and settings.value("reduce_motion", type=bool) is False
    win2.close()
    for w in (win, win2, dlg, dlg2):
        w.deleteLater()


def test_reduce_motion_makes_the_window_widgets_instant(qapp, tmp_path):
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    settings.setValue("reduce_motion", True)
    settings.sync()
    win, engine, _ = _make_window(tmp_path)
    assert _motion.reduced()
    win.show()
    qapp.processEvents()
    win.pitch_check.setChecked(False)
    win.bend_mode_combo.setCurrentIndex(1)
    assert win.pitch_check._pos.value == 0.0 and not win.pitch_check._pos.running
    assert not win.bend_mode_combo._anim.running and win.bend_mode_combo._anim.starts == 0
    win._show_run_state(True)
    assert not win.top_bar._loop.active and not win.status_dot._loop.active     # no pulsing ring / beating dot
    win.close()
    win.deleteLater()


def test_theme_tokens_are_applied_to_the_window(qapp, tmp_path):
    _purge_widgets(qapp)
    _theme.apply_theme(qapp, "Dark", "Scarlet")
    win, engine, _ = _make_window(tmp_path)
    try:
        win.resize(1000, 700)
        win.show()
        qapp.processEvents()
        assert _theme.qcolor("primary").name() == "#f0525f" and _theme.qcolor("panel").name() == "#2a2b30"
        assert qapp.palette().window().color().name() == "#1b1c1f"             # window: the charcoal behind the tabs
        sheet = qapp.styleSheet()
        for token in ("#2a2b30", "#34363c", "#222327", "#3d3f46", "#f0525f"):
            assert token in sheet
        assert "border-radius:12px" in sheet and "border-radius:8px" in sheet
        img = win.grab().toImage()
        assert img.pixelColor(img.width() // 2, img.height() - 3).name() == "#1b1c1f"   # the status bar is the window colour
        bar = win.top_bar.grab().toImage()
        assert bar.pixelColor(3, 3).name() == "#1b1c1f"                         # so is the top bar
        assert win.top_bar.height() >= 48 and win.run_btn.text() == "Start"
        # the active folder tab and the panel are one surface
        tabs = win.tabs
        tab_img = tabs.grab().toImage()
        pt = tabs._bar.tab_rect_visual(0).center().toPoint()
        assert tab_img.pixelColor(pt.x() - 30, 6).name() == "#2a2b30"           # the active tab (top of its body)
        assert tab_img.pixelColor(tabs.width() // 2, tabs.panel_top() + 6).name() == "#2a2b30"   # the panel
        _theme.apply_theme(qapp, "Light", "Scarlet")
        assert qapp.palette().window().color().name() == "#e6e8ec" and _theme.qcolor("panel").name() == "#f5f6f8"
        assert _theme.qcolor("primary").name() == _theme.build_tokens("Light", "Scarlet")["primary"]
        assert "#f5f6f8" in qapp.styleSheet() and _theme.tok("primary") in qapp.styleSheet()
        light = win.grab().toImage()
        assert light.pixelColor(light.width() // 2, light.height() - 3).name() == "#e6e8ec"
        assert win.top_bar.grab().toImage().pixelColor(3, 3).name() == "#e6e8ec"
    finally:
        _theme.apply_theme(qapp, "Dark", "Scarlet")
        win.close()
        win.deleteLater()


def test_the_theme_has_no_button_in_the_top_bar_but_a_gear_menu_action_and_a_glyph_gear(qapp, tmp_path):
    from voxmidi.ui.widgets import GlyphButton
    _theme.apply_theme(qapp, "Dark", "Scarlet")
    win, engine, settings = _make_window(tmp_path)
    try:
        assert isinstance(win.gear_btn, GlyphButton) and win.gear_btn.glyph() == "gear"     # drawn in code, no font glyph
        assert win.panic_btn.property("kind") == "danger"                       # PANIC stays clearly visible
        assert not hasattr(win, "theme_btn")
        win.act_theme.trigger()
        assert _theme.current() == "Light" and settings.value("theme", type=str) == "Light"
        assert win.act_theme.text() == "Switch to the dark theme"
        win.act_theme.trigger()
        assert _theme.current() == "Dark" and settings.value("theme", type=str) == "Dark"
        assert win.act_theme.text() == "Switch to the light theme"
    finally:
        _theme.apply_theme(qapp, "Dark", "Scarlet")
        win.close()
        win.deleteLater()


def test_live_bounce_is_off_by_default_and_a_setting(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    assert not win.live_motion() and not _motion.live_enabled()
    win.resize(1000, 700)
    win.show()
    for _i in range(3):
        qapp.processEvents()
    from dataclasses import replace as _replace
    st = _replace(engine.snapshot(), running=True, note=60, f0=261.6, raw_midi=60.0, triggers=(_info(1, "Kick", 36, 12),),
                  last_hit=(1, 100, 1), trigger_hits=1)
    engine.snapshot = lambda: st
    win._poll()
    for _i in range(3):
        qapp.processEvents()
    st = _replace(st, note=62, last_hit=(1, 100, 2), trigger_hits=2)
    engine.snapshot = lambda: st
    win._poll()
    assert win.wheel._pop.starts == 0 and win._pads[1]._spring.starts == 0     # engine data starts no animation
    shown = _quiet(win)
    dlg = _SettingsDialog(win, autostart_timer=False)
    assert not dlg.live_check.isChecked()
    dlg.live_check.setChecked(True)
    assert win.live_motion() and settings.value("live_motion", type=bool) is True
    win2, _e2, _s2 = _make_window(tmp_path)                                       # restored
    assert win2.live_motion()
    _motion.set_reduced(True)
    assert not _motion.live_enabled()                                             # Reduce motion wins
    for w in (win, win2, dlg):
        w.close()
        w.deleteLater()


def test_unchanged_polls_do_not_restart_animations(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    _motion.set_live(True)                       # the note pop and the pad spring are opt-in
    win.resize(1000, 700)
    win.show()
    for _i in range(3):
        qapp.processEvents()
    infos = (_info(1, "Kick", 36, takes=12), _info(2, "Snare", 38, takes=12))
    base = engine.snapshot()
    from dataclasses import replace as _replace
    st = _replace(base, running=True, note=60, cents=5.0, f0=261.6, raw_midi=60.05, triggers=infos,
                  last_hit=(1, 100, 1), trigger_hits=1, chords_enabled=True)
    engine.snapshot = lambda: st
    win._poll()
    for _i in range(3):
        qapp.processEvents()                   # the pads were just built: let them show before the next hit
    assert win.wheel._pop.starts == 1          # the note started its pop
    st = _replace(st, last_hit=(1, 100, 2), trigger_hits=2)
    engine.snapshot = lambda: st
    win._poll()
    assert win._pads[1]._spring.starts == 1    # the new hit sprang its pad
    chords_starts = win.chords_check._pos.starts
    for _i in range(25):                                                       # the 30 Hz timer with nothing new
        win._poll()
    assert win.wheel._pop.starts == 1 and win._pads[1]._spring.starts == 1
    assert win.chords_check._pos.starts == chords_starts
    assert win.status_dot.live is False        # the fake engine is not running: the dot stays idle
    # a real change does start a new animation, once
    assert _wait(qapp, lambda: not win.wheel._pop.running)
    st = _replace(st, note=62, last_hit=(2, 90, 3), trigger_hits=3)
    engine.snapshot = lambda: st
    win._poll()
    win._poll()
    assert win.wheel._pop.starts == 2 and win._pads[2]._spring.starts == 1
    win.grab()
    win.close()
    win.deleteLater()


def test_frame_stats_record_the_poll_and_paints(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    win.show()
    qapp.processEvents()
    _motion.STATS.reset()
    for _i in range(12):
        win._poll()
        qapp.processEvents()
    s = _motion.STATS.summary()
    assert s["poll"]["n"] == 12 and s["frame"]["n"] >= 10
    assert 0.0 < s["poll"]["median"] < 50.0 and s["poll"]["max"] >= s["poll"]["median"]
    assert s["frame"]["median"] >= s["poll"]["median"] * 0.99               # a frame is the poll plus its paints
    assert "UI " in win._ui_cost_text()
    win.close()
    win.deleteLater()


def test_toast_pops_up_for_messages_and_goes_away(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    win.resize(1000, 700)
    win.show()
    qapp.processEvents()
    assert isinstance(win.toast, Toast) and not win.toast.isVisible()
    win.show_error("cannot start audio: no device")
    assert win.toast.isVisible() and win.toast.text() == "cannot start audio: no device"
    assert "no device" in win.error_label.text()                               # the red status-bar text is still there
    assert _image_is_not_blank(_render_rect(win.toast, win.toast.width(), win.toast.height()))
    win.toast.dismiss()
    assert _wait(qapp, lambda: not win.toast.isVisible())                      # fades out, then hides
    win.close()
    win.deleteLater()


def test_alert_label_is_warn_coloured_and_shakes_only_with_motion(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)                                   # no MIDI port: the banner shows
    win.resize(1000, 700)
    win.show()
    qapp.processEvents()
    assert not win.banner.isHidden() and _theme.tok("warn_bg") in win.banner.styleSheet() \
        and "border-radius:12px" in win.banner.styleSheet()
    assert _wait(qapp, lambda: getattr(win.banner, "_shake_anim", None) is not None, 1.0)
    win.close()
    win.deleteLater()
    (tmp_path / "again").mkdir()
    s2 = QSettings(str(tmp_path / "again" / "s.ini"), QSettings.Format.IniFormat)
    s2.setValue("reduce_motion", True)
    s2.sync()
    win2, engine2, _ = _make_window(tmp_path / "again")
    win2.resize(1000, 700)
    win2.show()
    for _i in range(4):
        qapp.processEvents()
    assert getattr(win2.banner, "_shake_anim", None) is None
    win2.close()
    win2.deleteLater()


def test_settings_groups_collapse_with_a_rotating_arrow(qapp, tmp_path):
    win, engine, settings, dlg, shown = _settings(tmp_path)
    box = dlg.motion_check.parentWidget().parentWidget()
    assert box.is_open() and box.body.isVisibleTo(dlg) and box.arrow._rot.target == 90.0
    box.header.click()
    assert not box.is_open() and box.body.isHidden() and box.arrow._rot.target == 0.0
    box.header.click()
    assert box.is_open() and box.arrow._rot.target == 90.0
    win.close()
    win.deleteLater()
    dlg.deleteLater()


def test_pop_in_leaves_no_effect_behind_and_is_skipped_with_reduce_motion(qapp):
    from voxmidi.ui.widgets import pop_in
    from PyQt6.QtWidgets import QFrame
    host = QFrame()
    host.resize(200, 100)
    a, b = QFrame(host), QFrame(host)
    a.setGeometry(10, 10, 80, 40)
    b.setGeometry(100, 10, 80, 40)
    host.show()
    qapp.processEvents()
    _motion.set_reduced(True)
    assert pop_in([a, b]) == [] and a.graphicsEffect() is None             # reduce motion: nothing happens
    _motion.set_reduced(False)
    anims = pop_in([a, b], stagger_ms=20, duration_ms=120)
    assert len(anims) == 2 and a.graphicsEffect() is not None              # hidden until its turn
    assert _wait(qapp, lambda: a.graphicsEffect() is None and b.graphicsEffect() is None)
    assert a.geometry().topLeft() == QPoint(10, 10) and b.geometry().topLeft() == QPoint(100, 10)
    host.deleteLater()


def test_run_button_state_follows_the_engine_with_status_and_ring(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path, engine=RunEngine())
    win.resize(1000, 700)
    win.show()
    qapp.processEvents()
    assert win.run_btn.text() == "Start" and win.status_text.text() == "Stopped" and not win.run_btn.running
    engine.start()
    win._poll()
    assert win.run_btn.text() == "Stop" and win.run_btn.running and win.status_text.text() == "Listening"
    assert win.status_dot.live and win.top_bar._loop.active and win.status_dot._loop.active
    starts = win.run_btn._col.starts
    for _i in range(10):
        win._poll()
    assert win.run_btn._col.starts == starts                                  # a steady state starts nothing new
    engine.stop()
    win._poll()
    assert win.run_btn.text() == "Start" and not win.top_bar._loop.active
    win.grab()
    win.close()
    win.deleteLater()


# ======================================================================================== UI v2: studio console

import re as _re  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

from PyQt6.QtCore import QEvent as _QEvent, QPointF, Qt as _Qt  # noqa: E402,F401
from PyQt6.QtGui import QEnterEvent, QMouseEvent, QWheelEvent  # noqa: E402

from voxmidi.ui.widgets import (ActivityLight, ChipToggle, ColourSwatches, DotToggle, FolderTabWidget,  # noqa: E402
                                InputMeter, Knob)


def _send_mouse(widget, kind, pos, buttons=Qt.MouseButton.LeftButton, button=Qt.MouseButton.LeftButton,
                mods=Qt.KeyboardModifier.NoModifier):
    """A real mouse event with explicit modifiers (QTest.mouseMove cannot carry Shift)."""
    p = QPointF(pos)
    ev = QMouseEvent(kind, p, widget.mapToGlobal(p), button, buttons, mods)
    QApplication.sendEvent(widget, ev)


def _drag(knob, dx=0, dy=0, mods=Qt.KeyboardModifier.NoModifier, steps=4):
    """Press the middle of the knob, move by (dx, dy) in a few steps, release."""
    c = knob.disc_rect().center()
    _send_mouse(knob, QEvent.Type.MouseButtonPress, c, mods=mods)
    for i in range(1, steps + 1):
        _send_mouse(knob, QEvent.Type.MouseMove, QPointF(c.x() + dx * i / steps, c.y() + dy * i / steps), mods=mods)
    _send_mouse(knob, QEvent.Type.MouseButtonRelease, QPointF(c.x() + dx, c.y() + dy), buttons=Qt.MouseButton.NoButton,
                mods=mods)


def _wheel(knob, notches=1, mods=Qt.KeyboardModifier.NoModifier):
    from PyQt6.QtCore import QPoint
    c = knob.disc_rect().center()
    ev = QWheelEvent(c, knob.mapToGlobal(c), QPoint(0, 0), QPoint(0, int(120 * notches)), Qt.MouseButton.NoButton, mods,
                     Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(knob, ev)


def _make_knob(qapp, lo=0, hi=100, value=50, size="M", w=None):
    k = Knob("Test", size)
    k.setRange(lo, hi)
    k.setDefault(value)
    k.setValue(value)
    host = w or k
    host.show()
    for _ in range(3):
        qapp.processEvents()
    return k


def test_knob_has_the_qslider_api_and_emits_value_changed_only_on_change(qapp):
    k = _make_knob(qapp, 0, 100, 50)
    seen, pressed, released = [], [], []
    k.valueChanged.connect(seen.append)
    k.sliderPressed.connect(lambda: pressed.append(True))
    k.sliderReleased.connect(lambda: released.append(True))
    assert (k.minimum(), k.maximum(), k.value(), k.singleStep(), k.pageStep()) == (0, 100, 50, 1, 10)
    k.setValue(50)
    assert seen == []                                          # no change: no signal
    k.setValue(37)
    assert seen == [37] and k.value() == 37                    # a programmatic set lands exactly
    k.setValue(500)
    assert k.value() == 100 and seen == [37, 100]              # clamped to the range
    k.blockSignals(True)
    k.setValue(12)
    k.blockSignals(False)
    assert k.value() == 12 and seen == [37, 100]               # the quiet-set pattern of the window
    assert _wait(qapp, lambda: not k._shown.running)
    assert abs(k._shown.value - 0.12) < 1e-9                   # the arc followed it even with signals blocked
    k.setRange(0, 10)
    assert (k.minimum(), k.maximum()) == (0, 10) and k.value() == 10
    k.setSingleStep(2)
    k.setPageStep(5)
    assert (k.singleStep(), k.pageStep()) == (2, 5)
    _drag(k, dy=-10)
    assert pressed == [True] and released == [True] and not k.isSliderDown()
    k.deleteLater()


def test_knob_formatter_role_bipolar_default_label_and_accessibility(qapp):
    k = Knob("Gate", "S")
    k.setRange(-80, -20)
    k.setDefault(-50)
    k.setFormatter(lambda v: f"{v} dB")
    k.setValue(-35)
    assert k.valueText() == "-35 dB" and k.label() == "Gate" and k.default() == -50 and k.knob_size() == "S"
    assert k.accessibleName() == "Gate" and k.accessibleDescription() == "-35 dB"        # name = label, value text
    k.setValue(-60)
    assert k.accessibleDescription() == "-60 dB"
    assert k.role() == "primary"
    k.setRole("warm")
    assert k.role() == "warm"
    assert not k.isBipolar()
    k.setBipolar(True)
    assert k.isBipolar()
    k.setFormatter(lambda v: 1 / 0)                                # a broken formatter must not break painting
    assert k.valueText() == "-60"
    sizes = {s: Knob("x", s).disc_rect().width() for s in ("S", "M", "L")}
    assert sizes == {"S": 34.0, "M": 46.0, "L": 62.0}
    k.setFormatter(None)
    for s in ("S", "M", "L", "XS"):
        kn = Knob("Level", s)
        kn.setBipolar(s == "M")
        assert _image_is_not_blank(_render_rect(kn, kn.sizeHint().width(), kn.sizeHint().height()))
        kn.deleteLater()
    k.deleteLater()


def test_knob_drag_up_or_right_increases_with_at_least_3_px_per_step(qapp):
    k = _make_knob(qapp, 0, 100, 0)                                # 100 steps -> 300 px for the whole range
    _drag(k, dy=-150)
    assert 48 <= k.value() <= 52                                   # 150 px up = half the range
    _drag(k, dx=-75)
    assert 23 <= k.value() <= 27                                   # 75 px left = -25
    _drag(k, dx=75, dy=-75)                                        # up and right both count: +25 and +25
    assert 73 <= k.value() <= 77
    _drag(k, dy=5000)
    assert k.value() == 0                                          # dragging far down stops at the minimum
    _drag(k, dy=-5000)
    assert k.value() == 100
    k.deleteLater()


def test_knob_shift_drag_is_fine_x0_1_and_sliders_signals_bracket_the_drag(qapp):
    k = _make_knob(qapp, 0, 100, 50)
    pressed = []
    k.sliderPressed.connect(lambda: pressed.append(k.isSliderDown()))
    _drag(k, dy=-150, mods=Qt.KeyboardModifier.ShiftModifier)
    assert 54 <= k.value() <= 56                                   # a tenth of the normal 50 steps
    assert pressed == [True]
    k.deleteLater()


def test_knob_wheel_steps_by_one_and_shift_is_fine(qapp):
    k = _make_knob(qapp, 0, 100, 50)
    _wheel(k, 1)
    assert k.value() == 51
    _wheel(k, -3)
    assert k.value() == 48
    k.setSingleStep(5)
    _wheel(k, 1)
    assert k.value() == 53
    k.setSingleStep(1)
    for _ in range(10):
        _wheel(k, 1, Qt.KeyboardModifier.ShiftModifier)            # ten fine notches add up to one step
    assert k.value() == 54
    k.setEnabled(False)
    _wheel(k, 1)
    assert k.value() == 54
    k.deleteLater()


def test_knob_keyboard_arrows_page_keys_home_and_end(qapp):
    k = _make_knob(qapp, -10, 10, 0)
    k.setFocus()
    QTest.keyClick(k, Qt.Key.Key_Up)
    QTest.keyClick(k, Qt.Key.Key_Right)
    assert k.value() == 2
    QTest.keyClick(k, Qt.Key.Key_Down)
    QTest.keyClick(k, Qt.Key.Key_Left)
    QTest.keyClick(k, Qt.Key.Key_Left)
    assert k.value() == -1
    QTest.keyClick(k, Qt.Key.Key_PageUp)
    assert k.value() == 9                                          # +10
    QTest.keyClick(k, Qt.Key.Key_PageDown)
    QTest.keyClick(k, Qt.Key.Key_PageDown)
    assert k.value() == -10                                        # clamped
    QTest.keyClick(k, Qt.Key.Key_End)
    assert k.value() == 10
    QTest.keyClick(k, Qt.Key.Key_Home)
    assert k.value() == -10
    QTest.keyClick(k, Qt.Key.Key_A)                                # other keys are not eaten
    assert k.value() == -10
    k.deleteLater()


def test_knob_double_click_and_ctrl_click_reset_to_the_default(qapp):
    k = _make_knob(qapp, 0, 100, 50)
    k.setDefault(25)
    k.setValue(80)
    seen = []
    k.valueChanged.connect(seen.append)
    QTest.mouseDClick(k, Qt.MouseButton.LeftButton, pos=k.disc_rect().center().toPoint())
    assert k.value() == 25
    k.setValue(90)
    QTest.mouseClick(k, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier, k.disc_rect().center().toPoint())
    assert k.value() == 25 and not k.isSliderDown()
    assert seen == [25, 90, 25]
    b = _make_knob(qapp, -12, 12, 0)
    b.setBipolar(True)
    b.setDefault(0)
    b.setValue(7)
    b.reset()
    assert b.value() == 0
    k.deleteLater()
    b.deleteLater()


def test_knob_programmatic_changes_animate_but_a_user_drag_is_immediate(qapp):
    k = _make_knob(qapp, 0, 100, 0)
    k.setValue(60)
    assert k._shown.running and k._shown.target == 0.6 and k._shown.starts == 1   # the arc eases to it
    assert _wait(qapp, lambda: not k._shown.running)
    assert abs(k._shown.value - 0.6) < 1e-9
    starts = k._shown.starts
    _drag(k, dy=-22)
    assert k._shown.starts == starts and abs(k._shown.value - k.value() / 100.0) < 1e-9   # no lag under the finger
    _motion.set_reduced(True)
    k.setValue(10)
    assert not k._shown.running and abs(k._shown.value - 0.1) < 1e-9
    k.deleteLater()


def test_knob_shows_a_value_bubble_while_hovered_or_dragged_inside_a_window(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    win.show()
    qapp.processEvents()
    k = win.gate_slider                                           # an S knob: the bubble is its value read-out
    c = k.disc_rect().center()
    QApplication.sendEvent(k, QEnterEvent(c, c, k.mapToGlobal(c)))
    assert k._bubble is not None and k._bubble.isVisible() and k._bubble.parentWidget() is win
    assert "dB" in k._bubble._text
    QApplication.sendEvent(k, _QEvent(_QEvent.Type.Leave))
    assert not k._bubble.isVisible()
    _drag(k, dy=-20)
    assert not k._bubble.isVisible()                              # a drag that ended off the knob hides it again
    win.close()
    win.deleteLater()


def test_window_knobs_are_the_gate_stickiness_gain_volume_and_classification_window(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    for name, label, size in (("gate_slider", "Gate", "S"), ("stickiness_slider", "Stickiness", "S"),
                              ("gain_knob", "Input gain", "S"), ("sound_volume", "Built-in sound volume", "XS"),
                              ("trig_window_slider", "Classification window", "L")):
        k = getattr(win, name)
        assert isinstance(k, Knob) and k.accessibleName() == label and k.knob_size() == size, name
    assert win.stickiness_slider.valueText() == "50%" and win.gate_slider.valueText() == "-50 dB"
    assert win.gain_knob.valueText() == "+0.0 dB" and win.sound_volume.valueText() == "Volume 70%"
    win.gain_knob.setValue(15)                                    # half decibels: +7.5 dB reaches the engine
    assert engine.config.input_gain_db == 7.5 and win.gain_knob.valueText() == "+7.5 dB"
    assert win.apply_input_gain(-3.0) == "" and win.gain_knob.value() == -6           # the settings spin box follows
    win.close()
    win.deleteLater()


# -- the colour presets ---------------------------------------------------------------------------------------------

def test_the_four_colour_presets_have_the_specified_names_and_dark_colours(qapp):
    assert _theme.PRESET_NAMES == ("Scarlet", "Aqua", "Violet", "Jade") and _theme.DEFAULT_PRESET == "Scarlet"
    want = {"Scarlet": ("#f0525f", "#4fd1c1", "#8f93ff", "#f2d28a"), "Aqua": ("#39cfc3", "#f0609e", "#7c9cff", "#f2d28a"),
            "Violet": ("#a27cf5", "#f2b65c", "#56c2f0", "#f2d28a"), "Jade": ("#4cc98f", "#ef9f5e", "#6fa8f5", "#f0dc8a")}
    for name, cols in want.items():
        t = _theme.build_tokens("Dark", name)
        assert (t["primary"], t["secondary"], t["tertiary"], t["warm"]) == cols, name
    surf = _theme.SURFACES
    assert surf["Dark"]["window"] == "#1b1c1f" and surf["Dark"]["panel"] == "#2a2b30" and surf["Dark"]["raised"] == "#34363c"
    assert surf["Light"]["window"] == "#e6e8ec" and surf["Light"]["panel"] == "#f5f6f8" and surf["Light"]["raised"] == "#ffffff"


def test_every_preset_keeps_its_contrast_on_the_panel_in_both_themes(qapp):
    """>= 3:1 for arcs / fills / dots, >= 4.5:1 for text drawn in a role colour (and for the Light variants even on
    the recessed surface, which is the darkest thing a role colour is drawn on)."""
    for theme_name in _theme.THEMES:
        for preset in _theme.PRESET_NAMES:
            t = _theme.build_tokens(theme_name, preset)
            for role in _theme.ROLES:
                arc = _theme.contrast_ratio(t[role], t["panel"])
                txt = _theme.contrast_ratio(t[f"{role}_text"], t["panel"])
                assert arc >= 3.0, (theme_name, preset, role, "arc", round(arc, 2))
                assert txt >= 4.5, (theme_name, preset, role, "text", round(txt, 2))
                assert _theme.contrast_ratio(t[role], t["recess"]) >= 3.0, (theme_name, preset, role, "on recess")
                if theme_name == "Light":
                    assert _theme.contrast_ratio(t[role], t["recess"]) >= 4.5, (preset, role, "light on recess")
            for fill in ("primary", "secondary"):                       # text on a filled button / pad
                assert _theme.contrast_ratio(t[f"on_{fill}"], t[fill]) >= 4.5, (theme_name, preset, fill, "on-colour")
            assert _theme.contrast_ratio(t["muted"], t["panel"]) >= 4.5, (theme_name, "muted text")
            assert _theme.contrast_ratio(t["text"], t["panel"]) >= 10.0, (theme_name, "text")


def test_the_light_variants_are_the_computed_darkened_ones(qapp):
    for preset, cols in _theme.PRESETS.items():
        for role, base in cols.items():
            lv = _theme.light_variant(base)
            assert lv == _theme.build_tokens("Light", preset)[role]
            assert _theme.luminance(lv) <= _theme.luminance(base) + 1e-9      # darker, never lighter
            # the hue stays (to within rounding), only the lightness moved
            import colorsys
            h0 = colorsys.rgb_to_hls(*_theme._rgb(base))[0]
            h1 = colorsys.rgb_to_hls(*_theme._rgb(lv))[0]
            assert abs(h0 - h1) < 0.02, (preset, role)


def test_switching_the_preset_updates_the_tokens_live_and_persists(qapp, tmp_path):
    _purge_widgets(qapp)
    _theme.apply_theme(qapp, "Dark", "Scarlet")
    win, engine, settings, dlg, shown = _settings(tmp_path)
    try:
        sw = dlg.colour_swatches
        assert isinstance(sw, ColourSwatches) and sw.names() == ["Scarlet", "Aqua", "Violet", "Jade"]
        assert sw.currentPreset() == "Scarlet"
        win.show()
        dlg.show()
        qapp.processEvents()
        before = win.run_btn.grab().toImage()
        for name in ("Aqua", "Violet", "Jade", "Scarlet"):
            c = sw.swatch_rect(name).center().toPoint()
            QTest.mouseClick(sw, Qt.MouseButton.LeftButton, pos=c)
            qapp.processEvents()
            want = _theme.build_tokens("Dark", name)
            assert sw.currentPreset() == name and _theme.preset() == name == win.preset()
            assert _theme.qcolor("primary").name() == want["primary"] and _theme.tok("tertiary") == want["tertiary"]
            assert want["primary"] in qapp.styleSheet() and settings.value("accent", type=str) == name
            if name != "Scarlet":
                assert win.run_btn.grab().toImage() != before         # the Start pill is repainted in the new colour
        # the colour survives a theme switch, and the theme survives a colour switch
        sw.setCurrentPreset("Violet")
        win.set_theme("Light")
        assert _theme.preset() == "Violet" and _theme.qcolor("primary").name() == _theme.build_tokens("Light", "Violet")["primary"]
        win.set_theme("Dark")
        # a new run of the app restores it (QSettings key "accent")
        from voxmidi.app import apply_saved_theme
        _theme.apply_theme(qapp, "Dark", "Scarlet")
        assert _theme.preset() == "Scarlet"
        assert apply_saved_theme(qapp, settings=settings) == "Dark" and _theme.preset() == "Violet"
        settings.setValue("accent", "Bogus")
        apply_saved_theme(qapp, settings=settings)
        assert _theme.preset() == "Scarlet"                           # an unknown name falls back to the default
        assert win.set_preset("Nope") == "Scarlet"
    finally:
        _theme.apply_theme(qapp, "Dark", "Scarlet")
        win.close()
        win.deleteLater()
        dlg.deleteLater()


def test_themed_sheets_follow_the_preset_and_custom_widgets_repaint_in_it(qapp, tmp_path):
    _purge_widgets(qapp)
    _theme.apply_theme(qapp, "Dark", "Scarlet")
    win, engine, _ = _make_window(tmp_path)
    try:
        win.show()
        qapp.processEvents()
        sheet = win.pad_empty_label.styleSheet()
        _theme.apply_preset(qapp, "Jade")
        for w in qapp.allWidgets():
            raw = w.property(_theme._RAW)
            if raw is not None:
                assert w.styleSheet() == _theme.remap(str(raw)), type(w).__name__
        assert win.pad_empty_label.styleSheet() == sheet                  # (neutral colours do not change)
        wheel = win.wheel
        wheel.set_state(60, 0.0, 261.6, 60.0)
        img_a = _render_rect(wheel, 380, 380)
        _theme.apply_preset(qapp, "Scarlet")
        img_b = _render_rect(wheel, 380, 380)
        assert img_a != img_b                                             # the cached ring was redrawn for the preset
    finally:
        _theme.apply_theme(qapp, "Dark", "Scarlet")
        win.close()
        win.deleteLater()


def test_no_preset_or_accent_colour_is_hard_coded_outside_the_theme_module(qapp):
    """Every colour a widget draws with comes from a theme token: no preset hex (dark values or light variants) and
    none of the pre-v2 accent / status hexes is written in any other ui module."""
    hexes = set()
    for name in _theme.PRESET_NAMES:
        for th in _theme.THEMES:
            t = _theme.build_tokens(th, name)
            for key in list(_theme.ROLES) + [f"{r}_text" for r in _theme.ROLES]:
                hexes.add(t[key].lower())
    hexes |= {"#ff4a70", "#d31b45", "#30d158", "#ff9f0a", "#ff453a", "#bf5af2", "#0a84ff", "#ff375f", "#64d2ff"}
    ui_dir = _Path(_theme.__file__).parent
    pat = _re.compile("|".join(sorted(hexes)), _re.IGNORECASE)
    offenders = {}
    for f in sorted(ui_dir.glob("*.py")):
        if f.name == "theme.py":
            continue
        found = sorted(set(m.group(0).lower() for m in pat.finditer(f.read_text(encoding="utf-8"))))
        if found:
            offenders[f.name] = found
    assert offenders == {}


# -- dot toggle, chip, folder tabs, meter, lights -------------------------------------------------------------------

def test_dot_toggle_has_the_qcheckbox_semantics_and_springs_its_dot(qapp):
    d = DotToggle("Triggers", role="secondary")
    seen = []
    d.toggled.connect(seen.append)
    assert not d.isChecked() and d.text() == "Triggers" and d.isCheckable() and d.role() == "secondary"
    d.setChecked(True)
    d.setChecked(True)                                                 # no change: no second signal
    assert d.isChecked() and seen == [True]
    d.blockSignals(True)
    d.setChecked(False)                                                # the window's quiet-set pattern
    d.blockSignals(False)
    assert not d.isChecked() and seen == [True] and d._pos.target == 0.0
    _shown(d, qapp, 120, 28)
    QTest.mouseClick(d, Qt.MouseButton.LeftButton, pos=QPoint(8, 13))     # click the dot: on
    assert d.isChecked() and seen == [True, True] and d._pos.target == 1.0 and d._pos.running
    QTest.mouseClick(d, Qt.MouseButton.LeftButton, pos=QPoint(60, 13))    # click the title: it toggles too
    assert not d.isChecked() and seen == [True, True, False]
    d.setEnabled(False)
    QTest.mouseClick(d, Qt.MouseButton.LeftButton, pos=QPoint(8, 13))
    assert not d.isChecked()
    d.setEnabled(True)
    d.setFocus()
    QTest.keyClick(d, Qt.Key.Key_Space)
    assert d.isChecked()
    assert _wait(qapp, lambda: not d._pos.running)
    on = _render_rect(d, 120, 28)
    d.setChecked(False)
    assert _wait(qapp, lambda: not d._pos.running)
    off = _render_rect(d, 120, 28)
    assert _image_is_not_blank(on) and on != off                       # the dot is filled while on
    d.deleteLater()


def test_dot_toggle_is_instant_with_reduce_motion_and_the_window_uses_it(qapp, tmp_path):
    _motion.set_reduced(True)
    d = _shown(DotToggle("x"), qapp, 80, 28)
    d.setChecked(True)
    assert d._pos.value == 1.0 and not d._pos.running and d._pos.starts == 0
    d.deleteLater()
    _motion.set_reduced(False)
    win, engine, _ = _make_window(tmp_path)
    for name, role in (("pitch_check", "primary"), ("chords_check", "tertiary"), ("triggers_check", "secondary"),
                       ("bend_check", "primary")):
        w = getattr(win, name)
        assert isinstance(w, DotToggle) and w.role() == role, name
    assert isinstance(win.auto_check, ChipToggle) and win.auto_check.text() == "Auto"
    win.pitch_check.setChecked(False)
    assert engine.pitch_enabled is False
    win.close()
    win.deleteLater()


def test_chip_toggle_has_the_qcheckbox_semantics(qapp):
    c = ChipToggle("Auto")
    seen = []
    c.toggled.connect(seen.append)
    c.setChecked(True)
    c.setChecked(True)
    assert seen == [True] and c.isChecked()
    c.blockSignals(True)
    c.setChecked(False)
    c.blockSignals(False)
    assert not c.isChecked() and seen == [True]
    _shown(c, qapp, 60, 30)
    QTest.mouseClick(c, Qt.MouseButton.LeftButton)
    assert c.isChecked() and seen == [True, True]
    assert _render_rect(c, 60, 30) != (c.setChecked(False), _render_rect(c, 60, 30))[1]
    c.deleteLater()


def test_folder_tabs_keep_the_qtabwidget_api_and_join_the_panel(qapp, tmp_path):
    from voxmidi.ui.widgets import SegmentedTabWidget
    _theme.apply_theme(qapp, "Dark", "Scarlet")
    win, engine, _ = _make_window(tmp_path)
    tabs = win.tabs
    assert isinstance(tabs, FolderTabWidget) and isinstance(tabs, SegmentedTabWidget) and tabs.count() == 5
    win.resize(1000, 700)
    win.show()
    qapp.processEvents()
    bar = tabs.tabBar()
    assert bar.height() == 40 and tabs.panel_top() == 40
    for i in range(5):
        r = bar.tab_rect_visual(i)
        assert r.width() > 40 and r.height() > 20
    # clicking an inactive tab selects it (it is an ordinary QTabBar underneath)
    c = bar.tabRect(2).center()
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=c)
    assert tabs.currentIndex() == 2 and tabs.currentWidget() is win.key_tab_scroll
    # the active tab and the panel under it are the same colour, with no seam between them
    img = tabs.grab().toImage()
    px = bar.tab_rect_visual(2).center().toPoint()
    assert img.pixelColor(px.x() - 10, tabs.panel_top() - 3).name() == img.pixelColor(px.x() - 10, tabs.panel_top() + 3).name()
    # while an inactive tab shows the window colour behind it
    other = bar.tab_rect_visual(3).center().toPoint()
    assert img.pixelColor(other.x(), 6).name() == _theme.qcolor("window").name()
    win.close()
    win.deleteLater()


def test_input_meter_lights_dots_with_the_level_and_dims_them_while_the_gate_is_closed(qapp):
    m = InputMeter()
    m.resize(18, 300)
    m.set_gate(-50)
    _shown(m, qapp, 18, 300)
    m.set_level(-80.0, False)
    quiet = _render_rect(m, 18, 300)
    m.set_level(-30.0, True)
    loud = _render_rect(m, 18, 300)
    m.set_level(-30.0, False)
    dimmed = _render_rect(m, 18, 300)
    assert quiet != loud and loud != dimmed
    lit_before = m._lit
    m.set_level(float("nan"), True)                                    # garbage in: no crash, floor level
    assert m._lit == 0
    m.set_level(-30.0, True)
    assert m._lit == lit_before
    m.deleteLater()


def test_dragging_the_gate_tick_on_the_meter_changes_the_engine_gate(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    win.resize(1000, 700)
    win.show()
    qapp.processEvents()
    m = win.meter
    assert isinstance(m, InputMeter) and m.gate() == -50.0 and engine.gate_db == -50.0
    ys = lambda db: int(m._y_for_db(db))                              # noqa: E731
    QTest.mousePress(m, Qt.MouseButton.LeftButton, pos=QPoint(8, ys(-50)))
    QTest.mouseMove(m, QPoint(8, ys(-30)))
    QTest.mouseRelease(m, Qt.MouseButton.LeftButton, pos=QPoint(8, ys(-30)))
    assert abs(engine.gate_db - -30.0) <= 1.0 and win.gate_slider.value() == int(engine.gate_db)
    assert m.gate() == float(win.gate_slider.value()) and settings.value("gate_db", type=int) == win.gate_slider.value()
    QTest.mouseClick(m, Qt.MouseButton.LeftButton, pos=QPoint(8, ys(-70)))     # a click jumps the tick there
    assert abs(engine.gate_db - -70.0) <= 1.0
    QTest.mouseClick(m, Qt.MouseButton.LeftButton, pos=QPoint(8, 2))           # the top of the meter: clamped to the knob's range
    assert engine.gate_db == float(win.gate_slider.maximum())
    win.gate_slider.setValue(-45)                                      # the Gate knob moves the tick too
    assert m.gate() == -45.0 and engine.gate_db == -45.0
    win.close()
    win.deleteLater()


def test_activity_lights_light_up_and_blink_briefly(qapp):
    a = ActivityLight("MIDI out")
    assert not a.isOn() and not a.isFlashing() and a.text() == "MIDI out"
    a.flash()
    assert not a.isFlashing()                                          # off: a blink means nothing
    a.set_on(True)
    a.flash()
    assert a.isFlashing()
    assert _wait(qapp, lambda: not a.isFlashing(), 1.0)
    on_img = _render_rect(a, 90, 22)
    a.set_on(False)
    assert not a.isOn() and not a.isFlashing() and _render_rect(a, 90, 22) != on_img
    a.deleteLater()


def test_status_bar_lights_stats_clip_and_the_sound_controls(qapp, tmp_path):
    from dataclasses import replace as _replace
    win, engine, settings = _make_window(tmp_path, engine=RunEngine())
    win.resize(1000, 700)
    win.show()
    qapp.processEvents()
    engine.start()
    st = _replace(engine.snapshot(), running=True, midi_port="VoxMIDI", cpu_process_pct=12.4, samplerate=48000, note=60)
    engine.snapshot = lambda: st
    win._update_status()
    assert win.midi_light.isOn() and win.cpu_label.text() == "CPU 12%"
    assert win.stats_label.sizePolicy().horizontalPolicy() != win.cpu_label.sizePolicy().horizontalPolicy()
    width_before, bar_before = win.minimumSizeHint().width(), win.statusBar().minimumSizeHint().width()
    long_text = "x" * 5000
    win.stats_label.setText(long_text)
    win.error_label.setText(long_text)
    qapp.processEvents()
    assert win.minimumSizeHint().width() == width_before and win.statusBar().minimumSizeHint().width() == bar_before
    assert win.error_label.sizeHint().width() <= 360                   # clipped, not widened
    assert win.stats_label.text() == long_text                         # (the full text stays for the tooltip)
    # a note that leaves the app blinks the MIDI light
    win._apply_state(st)
    st2 = _replace(st, note=62)
    engine.snapshot = lambda: st2
    win._apply_state(st2)
    assert win.midi_light.isFlashing()
    # no port: the light is off
    engine.snapshot = lambda: _replace(st, midi_port="")
    win._update_status()
    assert not win.midi_light.isOn()
    # the Built-in light is the sound toggle, the Sound combo the melody preset
    assert win.sound_check.text() == "Built-in" and not win.sound_check.isChecked()
    win.sound_preset_combo.setCurrentIndex(win.sound_preset_combo.findData("Keys"))
    assert win._sound_prefs["melody"] == "Keys" and settings.value("sound_prefs", type=str).count("Keys") == 1
    engine.stop()
    win.close()
    win.deleteLater()


# -- the Play tab layout ---------------------------------------------------------------------------------------------

def test_play_tab_layout_zones_and_the_minimum_size_fit_960_by_660(qapp, tmp_path):
    from voxmidi.ui.expression_ui import ExpressionCluster
    from PyQt6.QtGui import QFontDatabase
    win, engine, _ = _make_window(tmp_path, ports=["VoxMIDI"], virtual="VoxMIDI")
    assert win.minimumSize().width() == 960 and win.minimumSize().height() == 660
    real_fonts = bool(QFontDatabase.families())                          # the offscreen platform has none: its text is wider
    w, h = (960, 660) if real_fonts else (1500, 760)
    win.resize(w, h)
    win.show()
    qapp.processEvents()
    if real_fonts:                                                       # (on the windows platform: nothing is squeezed)
        assert win.minimumSizeHint().width() <= 960 and win.minimumSizeHint().height() <= 660
    page = win.tabs.widget(0)
    zones = [win.meter, win.trigger_zone, win.pitch_zone]
    boxes = [w.mapTo(page, QPoint(0, 0)) for w in zones]
    assert boxes[0].x() < boxes[1].x() < boxes[2].x()                  # meter | triggers | pitch, left to right
    assert win.wheel.isVisible() and isinstance(win.expression, ExpressionCluster) and win.piano.width() > 400
    # the expression cluster sits to the right of the wheel; the piano is under both, as wide as the pitch zone
    assert win.expression.mapTo(win, QPoint(0, 0)).x() >= win.wheel.mapTo(win, QPoint(win.wheel.width() - 1, 0)).x()
    assert abs(win.piano.width() - win.pitch_zone.width()) <= 1
    assert win.piano.mapTo(win, QPoint(0, 0)).y() > win.wheel.mapTo(win, QPoint(0, win.wheel.height() - 1)).y()
    # every control of the pitch zone is inside it (nothing overlaps or is cut off)
    zone = win.pitch_zone.rect()
    for name in ("pitch_check", "gain_knob", "gate_slider", "stickiness_slider", "bend_check", "bend_range_spin",
                 "root_combo", "scale_combo", "auto_check", "chords_check", "chord_preset_combo", "octave_spin"):
        w = getattr(win, name)
        r = w.rect().translated(w.mapTo(win.pitch_zone, QPoint(0, 0)))
        assert zone.contains(r), name
    # the previously-visible controls that moved still exist and are reachable (popover / status bar / Settings)
    for name in ("input_combo", "exclusive_check", "port_combo", "refresh_btn", "bend_mode_combo", "chord_bend_check",
                 "redetect_btn", "key_label", "key_status", "notes_panel_play", "channel_spin", "sound_check",
                 "sound_volume", "sound_preset_combo", "midi_light", "cpu_label", "ui_label"):
        assert getattr(win, name) is not None, name
    assert win.input_combo.window() is win.device_popover and win.bend_mode_combo.window() is win.bend_popover
    assert win.redetect_btn.window() is win.key_popover
    win.close()
    win.deleteLater()


def test_device_chip_shows_a_short_name_and_opens_the_device_popover(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    win.show()
    qapp.processEvents()
    assert win.device_chip.text() == "Fake Mic"
    assert win._short_device("Microphone (Acme X700 Gaming Headset)  [WASAPI]") == "Acme X700 Gaming Headset"
    assert win._short_device("x" * 60).endswith("…") and len(win._short_device("x" * 60)) <= 26
    assert "Fake Mic" in win.device_chip.toolTip()
    win.device_chip.click()
    assert win.device_popover.isVisible()
    win.input_combo.setCurrentIndex(1)                                   # the popover's combo drives the chip
    assert win.device_chip.text() == "Fake Interface" and engine.config.device == 7
    win.device_popover.hide()
    win.close()
    win.deleteLater()


def test_profile_browser_prev_next_cycle_the_saved_profiles_and_save_shows_unsaved_changes(qapp, tmp_path):
    win, engine, settings = _make_window(tmp_path)
    shown = _quiet(win)
    win.show()
    qapp.processEvents()
    assert win.profile_btn.text() == "Profile: (none)" and win.profile_btn._display == ""
    assert win.profile_step(1) is False and "No saved profiles" in win._ui_error          # nothing to cycle yet
    assert not win.profile_prev_btn.isEnabled() and not win.profile_save_btn.is_active()
    for name in ("Alto", "Bass", "Choir"):
        assert win.profile_save_as(name)
    assert win.profile_names() == ["Alto", "Bass", "Choir"] and win._current_profile == "Choir"
    assert win.profile_prev_btn.isEnabled() and win.profile_next_btn.isEnabled()
    win.profile_next_btn.click()
    assert win._current_profile == "Alto"                                # wraps round
    win.profile_next_btn.click()
    assert win._current_profile == "Bass" and win.profile_btn._display == "Bass"
    win.profile_prev_btn.click()
    win.profile_prev_btn.click()
    assert win._current_profile == "Choir"                               # wraps the other way
    win.profile_prev_btn.click()
    assert win._current_profile == "Bass"
    # the save button: quiet while saved, filled while there are unsaved changes, quiet again after saving
    assert not win.profile_save_btn.is_active() and not win.profile_is_dirty()
    win.gate_slider.setValue(-33)
    assert win.profile_is_dirty() and win.profile_save_btn.is_active()
    assert "Unsaved" in win.profile_save_btn.toolTip()
    win.gate_slider.setValue(-50)                                        # changed back: nothing to save any more
    assert not win.profile_is_dirty() and not win.profile_save_btn.is_active()
    win.octave_spin.setValue(2)
    assert win.profile_save_btn.is_active()
    win.profile_save_btn.click()
    assert not win.profile_is_dirty() and not win.profile_save_btn.is_active()
    assert win._store().load("Bass")["performance"]["octave"] == 2
    # loading a profile is not an unsaved change
    win.profile_prev_btn.click()
    assert not win.profile_save_btn.is_active()
    # the name opens the existing profile menu; home goes back to Play
    win.tabs.setCurrentIndex(3)
    win.home_btn.click()
    assert win.tabs.currentIndex() == 0
    assert win.profile_btn.menu() is win.profile_menu
    win.close()
    win.deleteLater()


def test_expression_meter_click_toggles_and_right_click_jumps_to_its_assign_card(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    win.resize(1000, 700)
    win.show()
    qapp.processEvents()
    m = win.tracker_meters["eee"]
    assert m.parentWidget() is win.expression and not m.enabled
    QTest.mouseClick(m, Qt.MouseButton.LeftButton)                       # click: toggles the tracker, like the Assign switch
    assert m.enabled and win.assign_tab.cards["eee"].enabled_check.isChecked() and engine.tracker_configs["eee"].enabled
    QTest.mouseClick(m, Qt.MouseButton.LeftButton)
    assert not m.enabled and not engine.tracker_configs["eee"].enabled
    # right-click: a menu with "Edit in Assign tab"
    assert win.tabs.currentIndex() == 0
    QTest.mouseClick(m, Qt.MouseButton.RightButton)
    menu = m._menu
    assert menu is not None and [a.text() for a in menu.actions()] == ["Edit in Assign tab"]
    menu.actions()[0].trigger()
    assert win.tabs.currentWidget() is win.assign_scroll
    assert _wait(qapp, lambda: win._pending_card is None, 1.0)
    card = win.assign_tab.cards["eee"]
    vis = card.mapTo(win.assign_scroll.viewport(), QPoint(0, 0))
    assert 0 <= vis.y() < win.assign_scroll.viewport().height()          # scrolled into view
    menu.close()
    # hovering shows the CC number in place of the name, the tooltip names the CC and the channel
    m._hover = True
    assert _image_is_not_blank(_render_rect(m, 78, 78))
    assert f"CC {m.cc}" in m.toolTip() and f"channel {m.channel + 1}" in m.toolTip()
    win.close()
    win.deleteLater()


def test_meter_arcs_and_the_beam_repaint_only_on_real_changes(qapp):
    from voxmidi.ui.expression_ui import TrackerMeter
    m = TrackerMeter("aaa")
    _shown(m, qapp, 78, 78)
    paints = []
    orig = m.update
    m.update = lambda *a: (paints.append(1), orig(*a))[1]
    m.set_level(0.50)
    m.set_level(0.503)                                                   # < 0.5 %: no repaint
    m.set_level(0.5049)
    assert len(paints) == 1
    m.set_level(0.51)
    assert len(paints) == 2
    w = NoteWheel()
    _shown(w, qapp, 380, 380)
    w.set_state(60, 3.2, 261.63, 60.032)
    n = []
    orig = w.update
    w.update = lambda *a: (n.append(1), orig(*a))[1]
    w.set_state(60, 3.4, 261.63, 60.034)                                 # < 1 cent and < 1 Hz: nothing to redraw
    w.set_state(60, 3.45, 261.7, 60.0345)
    assert n == []
    w.set_state(60, 4.6, 261.63, 60.046)                                 # a whole cent further: repaint
    assert len(n) == 1
    m.deleteLater()
    w.deleteLater()


def test_the_wheel_beam_leans_with_the_cents_and_chord_tones_are_outlined(qapp):
    w = NoteWheel()
    w.resize(380, 380)
    w.set_key_mask(pitch_class_mask(0, "Major"))
    w.set_state(60, 0.0, 261.63, 60.0)
    assert w._note_angle() == 0.0                                        # C, dead on: straight up
    w.set_state(60, 50.0, 261.63, 60.5)
    assert abs(w._note_angle() - 15.0) < 1e-9                            # +50 cents: half way to the next segment
    w.set_state(60, -25.0, 261.63, 59.75)
    assert abs(w._note_angle() - -7.5) < 1e-9
    w.set_state(None, 0.0, 0.0, None)
    assert w._note_angle() is None
    w.set_state(64, 0.0, 329.6, 64.0)
    plain = _render_rect(w, 380, 380)
    w.set_chord_pcs({0, 4, 7})
    outlined = _render_rect(w, 380, 380)
    assert plain != outlined and w._chord_pcs == frozenset({0, 4, 7})
    w.set_chord_pcs(())
    assert _render_rect(w, 380, 380) == plain
    # out-of-key notes are recessed and unlabelled, in-key ones raised and labelled: the ring layer differs per mask
    w.set_key_mask(pitch_class_mask(2, "Natural minor"))
    assert _render_rect(w, 380, 380) != plain
    w.deleteLater()


def test_the_piano_shows_the_melody_in_primary_and_the_chord_in_tertiary(qapp):
    p = PianoKeyboard()
    p.resize(700, 76)
    p.set_active(60)
    melody = _render_rect(p, 700, 76)
    p.set_chord_notes((64, 67, 70, 12))                                   # (12 is outside the keyboard: ignored)
    both = _render_rect(p, 700, 76)
    assert melody != both and p._chord == frozenset({64, 67, 70})
    k = p.key_rect(60).center()
    assert both.pixelColor(int(k.x()), int(p.key_rect(60).bottom() - 24)).name() == _theme.qcolor("primary").name()
    k2 = p.key_rect(64)
    assert both.pixelColor(int(k2.center().x()), int(k2.bottom() - 24)).name() == _theme.qcolor("tertiary").name()
    p.set_chord_notes(())
    assert _render_rect(p, 700, 76) == melody
    p.deleteLater()


def test_play_pads_have_an_add_slot_and_the_empty_state_says_what_to_do(qapp, tmp_path):
    from voxmidi.ui.trigger_ui import AddPad
    win, engine, _ = _make_window(tmp_path)
    win.resize(1000, 700)
    win.show()
    qapp.processEvents()
    assert isinstance(win.add_slot, AddPad) and win.add_slot.isVisibleTo(win.pad_host)
    assert not win.pad_empty_label.isHidden() and "add" in win.pad_empty_label.text().lower()
    assert win.pad_grid.itemAtPosition(0, 0).widget() is win.add_slot            # the first empty slot
    win.add_slot.click()                                                         # adds a trigger and goes to Train
    assert len(engine.trigger_bank.infos()) == 1 and win.tabs.currentWidget() is win.train_tab
    assert win.pad_grid.itemAtPosition(0, 1).widget() is win.add_slot            # it moved to the next slot
    for _ in range(MAX_TRIGGERS):
        win.add_btn.click()
    assert len(engine.trigger_bank.infos()) == MAX_TRIGGERS and not win.add_slot.isVisibleTo(win.pad_host)
    assert not win.add_slot.isEnabled()
    win.close()
    win.deleteLater()


def test_pad_text_uses_the_secondary_colour_and_a_hit_lights_the_pad(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    infos = (_info(1, "Kick", 36, takes=12),)
    engine.snapshot = lambda: EngineState(triggers=infos)
    win._poll()
    pad = win._pads[1]
    assert pad.color.name() == _theme.qcolor("secondary").name()
    win.resize(1000, 700)
    win.show()
    qapp.processEvents()
    w, h = pad.width(), pad.height()
    idle = _render_rect(pad, w, h)
    pad.hit(127)
    lit = _render_rect(pad, w, h)
    assert idle != lit
    assert lit.pixelColor(w // 2, h - 14).name() != idle.pixelColor(w // 2, h - 14).name()   # the fill rises from the bottom
    win.close()
    win.deleteLater()


def test_the_colour_swatches_widget_selects_with_the_mouse_and_the_keyboard(qapp):
    sw = ColourSwatches()
    seen = []
    sw.presetChanged.connect(seen.append)
    _shown(sw, qapp, sw.sizeHint().width(), sw.sizeHint().height())
    assert sw.currentPreset() == "Scarlet"
    sw.setCurrentPreset("Scarlet")
    assert seen == []
    sw.setCurrentPreset("Nope")
    assert seen == [] and sw.currentPreset() == "Scarlet"
    QTest.mouseClick(sw, Qt.MouseButton.LeftButton, pos=sw.swatch_rect("Jade").center().toPoint())
    assert sw.currentPreset() == "Jade" and seen == ["Jade"]
    sw.setFocus()
    QTest.keyClick(sw, Qt.Key.Key_Left)
    QTest.keyClick(sw, Qt.Key.Key_Left)
    assert sw.currentPreset() == "Aqua"
    QTest.keyClick(sw, Qt.Key.Key_Left)
    QTest.keyClick(sw, Qt.Key.Key_Left)
    assert sw.currentPreset() == "Scarlet"
    a, b = _render_rect(sw, sw.width(), sw.height()), None
    sw.setCurrentPreset("Violet")
    b = _render_rect(sw, sw.width(), sw.height())
    assert _image_is_not_blank(a) and a != b                              # the selection ring moved
    sw.deleteLater()


def test_settings_appearance_has_theme_colour_reduce_motion_and_bounce(qapp, tmp_path):
    win, engine, settings, dlg, shown = _settings(tmp_path)
    box = dlg.motion_check.parentWidget().parentWidget()
    assert box.title_label.text() == "Appearance"
    assert box.isAncestorOf(dlg.theme_combo) and box.isAncestorOf(dlg.colour_swatches)
    assert box.isAncestorOf(dlg.motion_check) and box.isAncestorOf(dlg.live_check)
    assert [dlg.theme_combo.itemText(i) for i in range(dlg.theme_combo.count())] == ["Dark", "Light"]
    assert dlg.motion_check.text() == "Reduce motion" and dlg.live_check.text() == "Bounce on notes and pads"
    win.close()
    win.deleteLater()
    dlg.deleteLater()


# ------------------------------------------------------------------ knob: no skipped values, typed values

from PyQt6.QtGui import QContextMenuEvent, QFocusEvent, QKeyEvent  # noqa: E402
from PyQt6.QtWidgets import QLineEdit, QWidget  # noqa: E402


def test_knob_slow_drag_never_skips_a_value_even_on_a_wide_range(qapp):
    """Knobs must not skip values. A small range keeps 220 px; wider ranges get >= 3 px per step
    (up to 800 px), so moving the mouse a pixel or two at a time visits every value."""
    for lo, hi in ((0, 50), (0, 100), (0, 150), (20, 400)):
        k = _make_knob(qapp, lo, hi, lo)
        assert k._drag_px() == min(800.0, max(220.0, (hi - lo) * 3.0))
        seen = [k.value()]
        k.valueChanged.connect(seen.append)
        c = k.disc_rect().center()
        _send_mouse(k, QEvent.Type.MouseButtonPress, c)
        for i in range(1, 121):                                    # a slow drag: 1 px per mouse event
            _send_mouse(k, QEvent.Type.MouseMove, QPointF(c.x(), c.y() - i))
        _send_mouse(k, QEvent.Type.MouseButtonRelease, QPointF(c.x(), c.y() - 120), buttons=Qt.MouseButton.NoButton)
        jumps = [b - a for a, b in zip(seen, seen[1:])]
        assert jumps and max(jumps) == 1, (lo, hi, max(jumps))
        k.deleteLater()


def _press_key(w, key, text=""):
    QApplication.sendEvent(w, QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier, text))


def test_knob_right_click_types_a_value_with_or_without_units(qapp):
    from voxmidi.ui.widgets import KnobEditor
    host = QWidget()
    host.resize(300, 200)
    k = Knob("Gate", "M", parent=host)
    k.setRange(-80, -10)
    k.setValue(-50)
    k.setFormatter(lambda v: f"{v} dB")
    k.move(100, 50)
    host.show()
    qapp.processEvents()
    got, released = [], []
    k.valueChanged.connect(got.append)
    k.sliderReleased.connect(lambda: released.append(k.value()))
    c = k.disc_rect().center().toPoint()
    QApplication.sendEvent(k, QContextMenuEvent(QContextMenuEvent.Reason.Mouse, c, k.mapToGlobal(c)))
    ed = k._editor
    assert isinstance(ed, KnobEditor) and ed.isVisible() and ed.text() == "-50"
    ed.setText("-42 dB")
    _press_key(ed, Qt.Key.Key_Return)
    assert k.value() == -42 and got == [-42] and released == [-42] and k._editor is None
    # out of range clamps; a comma works as the decimal mark
    k.editValue().setText("-3,6")
    _press_key(k._editor, Qt.Key.Key_Return)
    assert k.value() == -10
    # no number: refused, stays open and marked invalid
    ed = k.editValue()
    ed.setText("loud")
    _press_key(ed, Qt.Key.Key_Return)
    assert k._editor is ed and ed.property("invalid") is True and k.value() == -10
    # Esc cancels
    ed.setText("-70")
    _press_key(ed, Qt.Key.Key_Escape)
    assert k._editor is None and k.value() == -10
    # Enter on the focused knob opens the editor too
    k.setFocus()
    _press_key(k, Qt.Key.Key_Return)
    assert k._editor is not None
    k._editor.close_editor(commit=False)
    host.deleteLater()


def test_knob_editor_applies_on_focus_out_and_respects_the_value_parser(qapp):
    host = QWidget()
    host.resize(300, 200)
    k = Knob("Input gain", "S", parent=host)
    k.setRange(-24, 60)                                            # half decibels, like the gain knob
    k.setFormatter(lambda x: f"{x / 2.0:+.1f} dB")
    k.setValueParser(lambda db: db * 2.0)
    other = QLineEdit(host)
    other.move(0, 150)
    host.show()
    qapp.processEvents()
    assert k.parseText("+3.5 dB") == 7 and k.parseText("nothing") is None and k.parseText("100") == 60
    ed = k.editValue()
    assert ed.text() == "+0.0"
    ed.setText("4.5")
    ed.focusOutEvent(QFocusEvent(QEvent.Type.FocusOut))           # clicking elsewhere applies
    assert k.value() == 9 and k._editor is None
    k.setEnabled(False)
    assert k.editValue() is None                                   # disabled knobs can't be typed into
    host.deleteLater()


def test_main_window_knobs_say_they_can_be_typed_into(qapp, tmp_path):
    win, engine, _ = _make_window(tmp_path)
    for k in (win.gain_knob, win.gate_slider, win.stickiness_slider):
        assert "Right-click" in k.toolTip()
    assert win.gain_knob.parseText("3") == 6                       # the gain knob counts half decibels
    assert "slides" in win.stickiness_slider.toolTip()
    win.close()


def test_stickiness_top_half_is_clearly_stickier():
    from voxmidi.dsp.tracker import stickiness_values
    lo, mid, hi = stickiness_values(0.0), stickiness_values(0.5), stickiness_values(1.0)
    assert mid["hysteresis_cents"] == 20.0 and mid["switch_slow_ms"] == 110.0      # the tuned default is unchanged
    assert hi["hysteresis_cents"] == 45.0 and hi["switch_slow_ms"] == 350.0
    assert lo["switch_slow_ms"] < mid["switch_slow_ms"] < hi["switch_slow_ms"]
