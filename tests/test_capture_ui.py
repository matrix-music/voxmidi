"""Capture UI: the Rec button, the take sheet (preview, key choice, tempo, drag, save, discard) and the takes folder.

Headless (QT_QPA_PLATFORM=offscreen). No audio or MIDI device is opened: the window gets a fake engine (or the
real one over FakeSD), an INI QSettings and LOCALAPPDATA in tmp_path, and the file dialog and QDrag.exec are
patched.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import mido
import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QPoint, QSettings, Qt
from PyQt6.QtGui import QDrag, QImage, QKeySequence
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QFileDialog

from voxmidi.audio.analyzer import KeySettings
from voxmidi.audio.engine import Engine, EngineState
from voxmidi.capture import Capture, ORIGINAL
from voxmidi.chords.player import ChordPlayer
from voxmidi.dsp.tracker import NOTE_OFF, NOTE_ON
from voxmidi.triggers.processor import TRIG_ON
from voxmidi.ui import capture_ui as cui
from voxmidi.ui import main_window as mw
from voxmidi.ui import theme as _theme
from voxmidi.ui.main_window import MainWindow

from .synth import SR, silence, voice
from .test_engine import FakeSD, RealtimeFeeder, wait_for
from .test_ui_smoke import FAKE_INPUTS, FAKE_OUTPUTS, _image_is_not_blank, qapp  # noqa: F401

from voxmidi.dsp.notes import midi_to_hz
from voxmidi.midi.output import MidiOut, RecordingPort


@pytest.fixture(autouse=True)
def _no_real_audio(monkeypatch, tmp_path):
    """No sound stream, and the user's real %LOCALAPPDATA% is never touched."""
    from voxmidi.sounds.engine import SoundEngine
    monkeypatch.setattr(SoundEngine, "start", lambda self: None)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "lad"))


class FakeCaptureEngine(Engine):
    """An Engine whose running flag and snapshot the test drives; start/stop_capture are recorded."""

    def __init__(self):
        super().__init__()
        self.fake_running = False
        self.state = EngineState()
        self.next_take = None
        self.calls = []

    @property
    def running(self) -> bool:
        return self.fake_running

    def snapshot(self):
        return self.state

    def set(self, **kw):
        self.state = replace(self.state, **kw)

    def start_capture(self):
        if not self.fake_running:
            raise RuntimeError("press Start first")
        self.calls.append("start")
        self.set(capturing=True, capture_s=0.0, capture_notes=0, capture_full=False)

    def stop_capture(self):
        self.calls.append("stop")
        take = self.next_take
        self.next_take = None
        self.set(capturing=False)
        if take is not None:
            self.last_take = take
        return take

    def stop(self):
        pass


def make_window(tmp_path, engine=None):
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    engine = engine or FakeCaptureEngine()
    engine.set_midi_port = lambda n: None
    engine.set_sound_enabled = lambda on, device=None: None
    win = MainWindow(engine, settings=settings, list_inputs=lambda: list(FAKE_INPUTS),
                     default_input=lambda: FAKE_INPUTS[0], list_ports=lambda: [], find_virtual_port=lambda: None,
                     autostart_timers=False, trigger_path=str(tmp_path / "triggers.json"),
                     profiles_folder=str(tmp_path / "profiles"), list_outputs=lambda: list(FAKE_OUTPUTS))
    return win, engine, settings


def make_take(tune=(62, 66, 69, 62, 64, 66, 67, 69), chords=True, hits=(0.5, 1.5, 2.5), off=0.3):
    """A D major tune sung a little sharp, with chords and trigger hits, built by hand."""
    key = KeySettings(2, "Major")
    cp = ChordPlayer()
    cp.enabled = True
    cp.set_key(key.root, key.scale)
    cap = Capture(SR, key, chord_player=cp if chords else None)
    t = 0.0
    for n in tune:
        cap.record(t, [(NOTE_ON, n, 100)])
        if chords:
            cap.record(t, cp.process([(NOTE_ON, n, 100)]))
        for _ in range(30):
            cap.on_hop(n + off)
        cap.record(t + 0.4, [(NOTE_OFF, n, 0)])
        t += 0.45
    if chords:
        cap.record(t, cp.release())
    for h in hits:
        cap.record(h, [(TRIG_ON, 36, 110)])
    return cap.finish(t + 0.2)


def empty_take():
    return Capture(SR, KeySettings()).finish()


def running_state(win, engine, **kw):
    engine.fake_running = True
    engine.set(running=True, **kw)
    win._poll()


def record_and_finish(win, engine, take):
    """Start a take through the Rec button and finish it with the given result."""
    running_state(win, engine)
    win.record_btn.click()
    assert engine.calls[-1] == "start"
    win._poll()
    engine.next_take = take
    win.record_btn.click()


def mid_notes(path, track_name="Melody"):
    mid = mido.MidiFile(str(path))
    for tr in mid.tracks:
        if any(m.is_meta and m.type == "track_name" and m.name == track_name for m in tr):
            return [m.note for m in tr if m.type == "note_on" and m.velocity > 0]
    return []


def mid_bpm(path):
    mid = mido.MidiFile(str(path))
    return next(mido.tempo2bpm(m.tempo) for m in mid.tracks[0] if m.type == "set_tempo")


def takes_dir(tmp_path):
    return tmp_path / "lad" / "VoxMIDI" / "takes"


# ------------------------------------------------------------------------------------------ Rec button

def test_rec_button_disabled_while_stopped_enabled_while_running(qapp, tmp_path):
    win, engine, _ = make_window(tmp_path)
    win._poll()
    assert not win.record_btn.isEnabled()
    assert win.record_btn.toolTip() == "Press Start first"
    running_state(win, engine)
    assert win.record_btn.isEnabled()
    assert "Ctrl+R" in win.record_btn.toolTip() and win.record_btn.toolTip() != "Press Start first"
    engine.fake_running = False
    engine.set(running=False)
    win._poll()
    assert not win.record_btn.isEnabled() and win.record_btn.toolTip() == "Press Start first"
    win.close()


def test_pressing_rec_while_stopped_says_press_start(qapp, tmp_path):
    win, engine, _ = make_window(tmp_path)
    win.toggle_capture()
    assert engine.calls == [] and "Start" in win.toast.text()
    win.close()


def test_ctrl_r_shortcut_toggles_recording(qapp, tmp_path):
    win, engine, _ = make_window(tmp_path)
    assert win.rec_shortcut.key() == QKeySequence("Ctrl+R")
    running_state(win, engine)
    win.show()
    win.activateWindow()
    QApplication.processEvents()
    QTest.keyClick(win, Qt.Key.Key_R, Qt.KeyboardModifier.ControlModifier)
    if not engine.calls:                      # an offscreen window may never become the active one
        win.rec_shortcut.activated.emit()
    assert engine.calls == ["start"]
    win._poll()
    assert win.record_btn.isRecording()
    engine.next_take = make_take()
    win.rec_shortcut.activated.emit()
    assert engine.calls == ["start", "stop"] and win.capture_sheet.isOpen()
    win.close()


def test_recording_state_is_shown_in_the_bar_and_status_bar(qapp, tmp_path):
    win, engine, _ = make_window(tmp_path)
    running_state(win, engine)
    assert win.rec_readout.isHidden() and win.rec_light.isHidden()
    win.record_btn.click()
    assert win.rec_readout.text() == "00:00 · 0 notes"      # shown at once, before the first second is up
    engine.set(capture_s=75.4, capture_notes=3)
    win._rec_text_t -= 1.1
    win._poll()
    assert win.record_btn.isRecording() and not win.rec_readout.isHidden() and not win.rec_light.isHidden()
    assert win.rec_readout.text() == "01:15 · 3 notes"
    assert win.rec_light.text() == "REC 01:15"
    # the readout changes at most once a second
    engine.set(capture_s=76.2, capture_notes=4)
    win._poll()
    assert win.rec_readout.text() == "01:15 · 3 notes"
    win._rec_text_t -= 1.1
    win._poll()
    assert win.rec_readout.text() == "01:16 · 4 notes" and win.rec_light.text() == "REC 01:16"
    win.grab()
    assert "Stop recording" in win.record_btn.toolTip()
    # recording ends
    engine.next_take = empty_take()
    win.record_btn.click()
    assert win.rec_readout.isHidden() and win.rec_light.isHidden() and not win.record_btn.isRecording()
    win.close()


def test_the_limit_finishes_the_take_and_toasts(qapp, tmp_path):
    win, engine, _ = make_window(tmp_path)
    running_state(win, engine)
    win.record_btn.click()
    win._poll()
    assert win.record_btn.isRecording()
    # the engine finishes the take by itself at its limit: capturing False, capture_full True, last_take set
    take = make_take()
    take.truncated = True
    engine.last_take = take
    engine.set(capturing=False, capture_s=3600.0, capture_notes=900, capture_full=True)
    win._poll()
    assert "limit" in win.toast.text()
    assert not win.record_btn.isRecording()
    assert win.capture_sheet.isOpen() and win.capture_sheet.entry.take is take
    assert engine.calls == ["start"]                  # nothing to stop: the take was already finished
    win.toast.hide()
    win._poll()
    win._poll()
    assert len(win.capture_entries()) == 1 and win.toast.isHidden()       # once, and the take is not added twice
    win.close()


# ------------------------------------------------------------------------------------- the take sheet

def test_finishing_a_take_opens_the_sheet_and_autosaves(qapp, tmp_path):
    win, engine, _ = make_window(tmp_path)
    take = make_take()
    assert not win.capture_sheet.isOpen()
    record_and_finish(win, engine, take)
    sheet = win.capture_sheet
    assert sheet.isOpen() and sheet.entry.take is take
    assert sheet.chip_notes.text() == "8 melody notes"
    n_chords = cui.take_counts(take)[1]
    assert n_chords >= 1 and sheet.chip_chords.text() == f"{n_chords} chord changes"
    assert sheet.chip_hits.text() == "3 trigger hits"
    assert sheet.duration_label.text() == cui.fmt_duration(take.seconds)
    # the auto-save: in the takes folder, as played, at the remembered tempo (120)
    files = list(takes_dir(tmp_path).glob("*.mid"))
    assert len(files) == 1 and files[0] == sheet.entry.path
    assert "(as played)" in files[0].name and files[0].name.startswith("VoxMIDI take ")
    assert mid_notes(files[0]) == [n.note for n in take.notes]
    assert mid_bpm(files[0]) == pytest.approx(120, abs=0.01)
    assert win.capture_takes_dir() == tmp_path / "lad" / "VoxMIDI" / "takes"
    win.grab()
    win.close()


def test_chord_changes_are_counted_per_moment_not_per_note(qapp):
    take = make_take()
    from voxmidi.chords.player import CHORD_ON
    notes, chords, hits = cui.take_counts(take)
    moments = {round(e[0], 3) for e in take.events if e[1] == CHORD_ON}
    ons = [e for e in take.events if e[1] == CHORD_ON]
    assert (notes, hits) == (8, 3) and chords == len(moments) and 0 < chords <= len(ons)
    assert chords < len(ons) or len(ons) == len(moments)


def test_key_switch_has_the_three_choices_and_the_preview_follows_it(qapp, tmp_path):
    win, engine, _ = make_window(tmp_path)
    take = make_take()
    record_and_finish(win, engine, take)
    sheet = win.capture_sheet
    sw = sheet.key_switch
    assert [sw.itemText(i) for i in range(sw.count())] == ["As played", "Suggested: D major", "Pick"]
    assert sw.currentIndex() == 0 and sheet.key_choice() == "original" and sheet.key_spec() == ORIGINAL
    assert sw.isItemEnabled(1) and sheet.suggestion() is not None
    played = [n for _s, _e, n in sheet.roll.data().melody]
    assert played == [n.note for n in take.notes]
    assert sheet.pick_row.isHidden()

    # Pick C major: the preview is the re-snapped melody (and the chords the file regenerates)
    sw.setCurrentIndex(2)
    assert not sheet.pick_row.isHidden()
    sheet.pick_root.setCurrentIndex(0)
    sheet.pick_scale.setCurrentText("Major")
    want = [n.note for n in take.resnap(KeySettings(0, "Major"))]
    assert [n for _s, _e, n in sheet.roll.data().melody] == want and want != played
    chords_c = sorted(n for _s, _e, n in sheet.roll.data().chords)
    assert chords_c and chords_c != sorted(n for _s, _e, n in cui.build_roll(take).chords)
    assert sheet.key_spec() == KeySettings(0, "Major") and sheet.key_name() == "C major"

    # Suggested = D major: the melody the same as played (it was sung in D major)
    sw.setCurrentIndex(1)
    assert sheet.key_spec() == KeySettings(2, "Major")
    assert [n for _s, _e, n in sheet.roll.data().melody] == [n.note for n in take.resnap(KeySettings(2, "Major"))]
    assert "Confidence" in sheet.key_hint.text() and "%" not in sheet.key_hint.text()

    # back to As played
    sw.setCurrentIndex(0)
    assert [n for _s, _e, n in sheet.roll.data().melody] == played
    win.close()


def test_preview_is_painted_once_per_change(qapp, tmp_path):
    win, engine, _ = make_window(tmp_path)
    record_and_finish(win, engine, make_take())
    sheet = win.capture_sheet
    win.show()
    sheet.roll.grab()
    n0 = sheet.roll.renders
    assert n0 >= 1
    for _ in range(5):
        win._poll()                         # the 30 Hz poll never touches the preview
        sheet.roll.grab()
    assert sheet.roll.renders == n0
    img = sheet.roll.grab().toImage()
    assert _image_is_not_blank(img.convertToFormat(QImage.Format.Format_ARGB32))
    sheet.key_switch.setCurrentIndex(2)
    sheet.roll.grab()
    assert sheet.roll.renders == n0 + 1
    sheet.key_switch.setCurrentIndex(0)     # cached data object again, but a new pixmap is rendered once
    sheet.roll.grab()
    assert sheet.roll.renders == n0 + 2
    win.close()


def test_an_unchanged_poll_repaints_nothing_of_the_capture_ui(qapp, tmp_path):
    win, engine, _ = make_window(tmp_path)
    running_state(win, engine)
    win.show()
    QApplication.processEvents()
    calls = []
    for name in ("record_btn", "rec_readout", "rec_light"):
        w = getattr(win, name)
        orig = w.update
        w.update = (lambda orig=orig, name=name, *a: (calls.append(name), orig(*a)))
    win.record_btn.click()
    engine.set(capture_s=1.2, capture_notes=1)
    win._poll()
    calls.clear()
    for _ in range(20):
        win._poll()
    assert calls == []
    win.close()


def test_tempo_is_remembered(qapp, tmp_path):
    win, engine, settings = make_window(tmp_path)
    assert win.capture_sheet.tempo() == 120
    win.capture_sheet.tempo_knob.setValue(96)
    assert settings.value("capture_tempo", type=int) == 96
    win.close()
    win2, _, _ = make_window(tmp_path)
    assert win2.capture_sheet.tempo() == 96
    win2.close()
    # a bad stored value falls back to the default
    s = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    s.setValue("capture_tempo", 5000)
    s.sync()
    win3, _, _ = make_window(tmp_path)
    assert win3.capture_sheet.tempo() == 120
    win3.close()


def test_autosave_uses_the_remembered_tempo(qapp, tmp_path):
    win, engine, _ = make_window(tmp_path)
    win.capture_sheet.tempo_knob.setValue(140)
    record_and_finish(win, engine, make_take())
    assert mid_bpm(win.capture_sheet.entry.path) == pytest.approx(140, abs=0.01)
    win.close()


def test_save_writes_a_valid_midi_file_in_the_chosen_key_and_tempo(qapp, tmp_path, monkeypatch):
    win, engine, settings = make_window(tmp_path)
    take = make_take()
    record_and_finish(win, engine, take)
    sheet = win.capture_sheet
    sheet.key_switch.setCurrentIndex(2)
    sheet.pick_root.setCurrentIndex(9)
    sheet.pick_scale.setCurrentText("Natural minor")
    sheet.tempo_knob.setValue(133)
    seen = {}

    def fake_dialog(parent, title, default, filt):
        seen["default"] = default
        return str(tmp_path / "out" / "my take"), "MIDI files (*.mid)"
    (tmp_path / "out").mkdir()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(fake_dialog))
    sheet.save_btn.click()
    out = tmp_path / "out" / "my take.mid"
    assert out.is_file()
    name = Path(seen["default"]).name
    stamp = sheet.entry.stamp.strftime("%Y-%m-%d %H-%M")
    assert name == f"VoxMIDI take {stamp} (A natural minor).mid"
    mid = mido.MidiFile(str(out))
    assert mid.type == 1 and mid_bpm(out) == pytest.approx(133, abs=0.01)
    want = [n.note for n in take.resnap(KeySettings(9, "Natural minor"))]
    assert mid_notes(out) == want
    assert settings.value("capture_save_dir", type=str) == str(tmp_path / "out")
    # a cancelled dialog writes nothing
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a: ("", "")))
    before = sorted((tmp_path / "out").iterdir())
    sheet.save_btn.click()
    assert sorted((tmp_path / "out").iterdir()) == before
    win.close()


def test_drag_tile_writes_the_file_and_builds_a_file_url_mime(qapp, tmp_path, monkeypatch):
    win, engine, _ = make_window(tmp_path)
    take = make_take()
    record_and_finish(win, engine, take)
    sheet = win.capture_sheet
    sheet.key_switch.setCurrentIndex(2)
    sheet.pick_root.setCurrentIndex(0)
    sheet.pick_scale.setCurrentText("Major")
    sheet.tempo_knob.setValue(150)
    got = []

    def fake_exec(self, *a, **k):
        m = self.mimeData()
        got.append((m.hasUrls(), [u.toLocalFile() for u in m.urls()], m.formats()))
        return Qt.DropAction.IgnoreAction
    monkeypatch.setattr(QDrag, "exec", fake_exec)
    win.show()
    tile = sheet.drag_tile
    assert tile.isEnabled()
    # a plain click does not start a drag
    QTest.mouseClick(tile, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(20, 20))
    assert got == []
    # press, then move beyond the drag distance
    QTest.mousePress(tile, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(20, 20))
    QTest.mouseMove(tile, QPoint(60, 30))
    assert len(got) == 1 and tile.drags == 1
    has_urls, paths, formats = got[0]
    assert has_urls and "text/uri-list" in formats and len(paths) == 1
    f = Path(paths[0])
    assert f.is_file() and f.suffix == ".mid" and f.parent == takes_dir(tmp_path) and "(C major)" in f.name
    assert mid_bpm(f) == pytest.approx(150, abs=0.01)
    assert mid_notes(f) == [n.note for n in take.resnap(KeySettings(0, "Major"))]
    assert f in sheet.entry.files
    QTest.mouseRelease(tile, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(60, 30))
    assert "150 BPM" in tile.sub_text() and "C major" in tile.sub_text()
    win.close()


def test_engine_stop_while_recording_shows_the_take(qapp, tmp_path, monkeypatch):
    fake = FakeSD()
    monkeypatch.setattr("voxmidi.audio.engine.sd", lambda: fake)
    eng = Engine(midi=MidiOut(RecordingPort(), "rec"))
    win, _, _ = make_window(tmp_path, engine=eng)
    try:
        eng.start()
        win._poll()
        assert win.record_btn.isEnabled()
        win.record_btn.click()
        assert wait_for(lambda: eng.snapshot().capturing, 1.0)
        f = RealtimeFeeder(fake.stream.callback, np.concatenate([silence(0.2), voice(midi_to_hz(57), 0.6)]))
        f.start()
        f.join(timeout=5)
        assert wait_for(lambda: eng.snapshot().note is not None, 1.0)
        win._poll()
        assert win.record_btn.isRecording() and not win.capture_sheet.isOpen()
        win.run_btn.click()                              # Stop pressed while recording
        assert not eng.running and eng.last_take is not None
        assert win.capture_sheet.isOpen() and win.capture_sheet.entry.take is eng.last_take
        assert [n.note for n in win.capture_sheet.entry.take.notes] == [57]
        assert win.capture_sheet.entry.path is not None and win.capture_sheet.entry.path.is_file()
        assert not win.record_btn.isRecording() and not win.record_btn.isEnabled()
        # the same take is not registered twice by later polls
        win._poll()
        win._poll()
        assert len(win.capture_entries()) == 1
    finally:
        eng.stop()
        win.close()


def test_engine_stopped_on_its_own_is_noticed_by_the_poll(qapp, tmp_path):
    win, engine, _ = make_window(tmp_path)
    running_state(win, engine)
    win.record_btn.click()
    win._poll()
    # the engine finishes the take by itself (audio stopped)
    take = make_take()
    engine.fake_running = False
    engine.last_take = take
    engine.set(running=False, capturing=False)
    win._poll()
    assert win.capture_sheet.isOpen() and win.capture_sheet.entry.take is take
    assert len(win.capture_entries()) == 1
    win._poll()
    assert len(win.capture_entries()) == 1
    win.close()


def test_discard_deletes_the_take_and_its_files(qapp, tmp_path, monkeypatch):
    win, engine, _ = make_window(tmp_path)
    record_and_finish(win, engine, make_take())
    sheet = win.capture_sheet
    entry = sheet.entry
    sheet.key_switch.setCurrentIndex(2)
    monkeypatch.setattr(QDrag, "exec", lambda self, *a, **k: Qt.DropAction.IgnoreAction)
    sheet.drag_tile.dragRequested.emit()
    files = [f for f in takes_dir(tmp_path).glob("*.mid")]
    assert len(files) == 2
    # No: nothing happens
    win._confirm = lambda title, text: False
    sheet.discard_btn.click()
    assert sheet.isOpen() and len(list(takes_dir(tmp_path).glob("*.mid"))) == 2
    # Yes: the take, its auto-save and the dragged file go; the sheet closes
    win._confirm = lambda title, text: True
    sheet.discard_btn.click()
    assert not sheet.isOpen() and list(takes_dir(tmp_path).glob("*.mid")) == []
    assert entry not in win.capture_entries()
    # a fresh take after a discard still works
    record_and_finish(win, engine, make_take())
    assert win.capture_sheet.isOpen() and len(win.capture_entries()) == 1
    win.close()


def test_empty_take_disables_suggested_and_saves_nothing(qapp, tmp_path):
    win, engine, _ = make_window(tmp_path)
    record_and_finish(win, engine, empty_take())
    sheet = win.capture_sheet
    assert sheet.isOpen()
    assert not sheet.key_switch.isItemEnabled(1) and sheet.key_switch.itemText(1) == "Suggested"
    assert sheet.suggestion() is None
    assert sheet.chip_notes.text() == "0 melody notes" and sheet.chip_hits.text() == "0 trigger hits"
    assert not sheet.drag_tile.isEnabled() and not sheet.save_btn.isEnabled()
    assert sheet.discard_btn.text() == "Close"
    assert not takes_dir(tmp_path).exists() or list(takes_dir(tmp_path).glob("*.mid")) == []
    # the disabled segment cannot be chosen by a click
    sheet.show()
    win.show()
    r = sheet.key_switch._rects()[1]
    QTest.mouseClick(sheet.key_switch, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     QPoint(int(r.center().x()), int(r.center().y())))
    assert sheet.key_switch.currentIndex() == 0
    sheet.discard_btn.click()              # an empty take closes without asking
    assert not sheet.isOpen()
    win.close()


def test_escape_and_x_close_the_sheet_and_a_new_recording_closes_it_too(qapp, tmp_path):
    win, engine, _ = make_window(tmp_path)
    record_and_finish(win, engine, make_take())
    sheet = win.capture_sheet
    assert sheet.isOpen() and win.sheet_esc.isEnabled()
    win.sheet_esc.activated.emit()
    assert not sheet.isOpen() and not win.sheet_esc.isEnabled()
    win.open_take(win.capture_entries()[-1])
    assert sheet.isOpen()
    sheet.close_btn.click()
    assert not sheet.isOpen()
    win.open_take(win.capture_entries()[-1])
    win.record_btn.click()                 # recording again frees the wheel
    win._poll()
    assert not sheet.isOpen()
    win.close()


def test_only_the_last_takes_stay_in_memory_and_recent_files_are_listed(qapp, tmp_path, monkeypatch):
    win, engine, _ = make_window(tmp_path)
    running_state(win, engine)
    entries = []
    for i in range(cui.TAKE_MEMORY + 2):
        engine.next_take = make_take(tune=(60 + i, 64 + i))
        win.record_btn.click()
        win._poll()
        engine.next_take = make_take(tune=(60 + i, 64 + i))
        win.record_btn.click()
        entries.append(win.capture_sheet.entry)
        # each file needs its own second in the name
        entries[-1].stamp = datetime(2026, 10, 16, 12, 0, i)
        time.sleep(0.01)
    assert len(win.capture_entries()) == cui.TAKE_MEMORY
    assert win.capture_entries() == entries[-cui.TAKE_MEMORY:]
    revealed = []
    win._reveal = lambda p: revealed.append(p)
    win._rebuild_recent_menu()
    labels = [a.text() for a in win.recent_menu.actions() if not a.isSeparator()]
    assert any("Older takes" in t for t in labels) or len(win.recent_files()) <= cui.TAKE_MEMORY
    assert labels[-1] == "Open the takes folder"
    assert len(win.recent_files()) <= cui.RECENT_FILES
    # an in-memory take reopens in the panel
    win.capture_sheet.hide_sheet()
    acts = [a for a in win.recent_menu.actions() if "·" in a.text()]
    assert acts
    acts[0].trigger()
    assert win.capture_sheet.isOpen()
    win.close()


def test_older_files_are_offered_as_files_only(qapp, tmp_path):
    win, engine, _ = make_window(tmp_path)
    d = takes_dir(tmp_path)
    d.mkdir(parents=True)
    for i in range(12):
        f = d / f"VoxMIDI take 2026-10-01 10-00-{i:02d} (as played).mid"
        mido.MidiFile().save(str(f))
        os.utime(f, (1_700_000_000 + i, 1_700_000_000 + i))
    assert len(win.recent_files()) == cui.RECENT_FILES
    assert win.recent_files()[0].name.endswith("10-00-11 (as played).mid")
    revealed = []
    win._reveal = lambda p: revealed.append(p)
    win._rebuild_recent_menu()
    acts = [a for a in win.recent_menu.actions() if not a.isSeparator()]
    assert acts[0].text().startswith("Older takes") and not acts[0].isEnabled()
    acts[1].trigger()
    assert revealed == [win.recent_files()[0]]
    win.close()


def test_closing_while_recording_keeps_the_take(qapp, tmp_path):
    win, engine, _ = make_window(tmp_path)
    running_state(win, engine)
    win.record_btn.click()
    win._poll()
    engine.next_take = make_take()
    win.close()
    assert len(list(takes_dir(tmp_path).glob("*.mid"))) == 1


def test_gear_menu_has_the_recent_takes_submenu(qapp, tmp_path):
    win, _, _ = make_window(tmp_path)
    assert win.recent_menu.menuAction() in win.gear_menu.actions()
    assert win.capture_sheet.recent_btn.menu() is win.recent_menu
    win.close()


def test_scale_list_is_the_key_controls_list():
    assert cui.SCALES_UI == mw.SCALES_UI


@pytest.mark.parametrize("theme_name,preset", [("Dark", "Scarlet"), ("Light", "Aqua"), ("Dark", "Jade")])
def test_sheet_and_bar_paint_in_every_look(qapp, tmp_path, theme_name, preset):
    old = (_theme.current(), _theme.preset())
    try:
        _theme.apply_theme(qapp, theme_name, preset)
        win, engine, _ = make_window(tmp_path)
        record_and_finish(win, engine, make_take())
        win.show()
        img = win.capture_sheet.grab().toImage().convertToFormat(QImage.Format.Format_ARGB32)
        assert _image_is_not_blank(img)
        engine.set(capturing=True, capture_s=5.0, capture_notes=2)
        win._poll()
        assert _image_is_not_blank(win.top_bar.grab().toImage().convertToFormat(QImage.Format.Format_ARGB32))
        win.close()
    finally:
        _theme.apply_theme(qapp, old[0], old[1])
