"""Setup / calibration wizard: devices, room noise, vocal range, vowels, summary.

The wizard changes nothing until the last page's Apply button. Measurements only listen;
the one thing it does for itself is start the audio on the chosen microphone (it needs
audio to listen) and leave it running. Cancel puts the microphone choice back.

All engine access goes through `host.engine` and the `setup_*` methods of the main window.
"""

from __future__ import annotations

import logging
import sys
import time

from PyQt6.QtCore import QTimer, Qt, pyqtSignal
from PyQt6.QtWidgets import (QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QProgressBar,
                             QPushButton, QVBoxLayout, QWidget, QWizard, QWizardPage)

from ..audio.engine import recommend_calibration
from ..dsp.notes import hz_to_midi, note_name
from ..expression.trackers import VOWELS
from .guard import guarded
from .theme import BAD, MUTED, OK, PRIMARY_TEXT, WARN, themed
from .widgets import AlertLabel, ToggleSwitch

log = logging.getLogger(__name__)

PAGE_DEVICES, PAGE_NOISE, PAGE_RANGE, PAGE_VOWELS, PAGE_SUMMARY = range(5)
MEASURE_SECONDS = 3.0
VOWEL_SECONDS = 2.0
START_TIMEOUT_S = 3.0          # the engine must report "measuring" within this long of start_measure
POLL_MS = 50
DIM = MUTED
OK_COLOR, WARN_COLOR, BAD_COLOR = OK, WARN, BAD
MIC_TIP = "A dynamic microphone close to your mouth gives the cleanest notes."
NO_PORT_TEXT = "(none)"

LOOPMIDI_HTML = (
    "<b>No MIDI port found.</b> VoxMIDI needs a virtual MIDI cable to reach your DAW:"
    "<ol style='margin-top:2px;margin-bottom:0'>"
    "<li>Install <b>loopMIDI</b> (Tobias Erichsen).</li>"
    "<li>In loopMIDI, type the name <b>VoxMIDI</b> and press the <b>+</b> button.</li>"
    "<li>In FL Studio open <b>Options &gt; MIDI Settings</b> and enable that port under <b>Input</b>.</li>"
    "<li>Press <b>Refresh</b> here.</li>"
    "</ol>"
)


if sys.platform == "darwin":
    LOOPMIDI_HTML = ("<b>MIDI output unavailable.</b> Refresh and select VoxMIDI (Virtual MIDI), "
                    "or use the built-in sounds without a DAW.")


def hz_note(hz: float) -> str:
    """440 -> 'A4' ('' when there is no pitch)."""
    try:
        return note_name(int(round(hz_to_midi(float(hz))))) if float(hz) > 0 else ""
    except (ValueError, OverflowError):
        return ""


def hz_text(hz: float) -> str:
    n = hz_note(hz)
    return f"{float(hz):.0f} Hz ({n})" if n else f"{float(hz):.0f} Hz"


def _lookup(st, kind: str):
    for k, res in tuple(getattr(st, "measurements", ()) or ()):
        if k == kind:
            return dict(res)
    return None


def _label(text: str = "", color: str | None = None, wrap: bool = True) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(wrap)
    lab.setTextFormat(Qt.TextFormat.RichText)
    if color:
        themed(lab, f"color:{color};")
    return lab


# ---------------------------------------------------------------------------- one measurement

class MeasureWidget(QWidget):
    """Instruction + Start/Retry button + progress bar + result line for one engine measurement."""

    resultChanged = pyqtSignal()
    started = pyqtSignal()

    def __init__(self, get_engine, kind: str, prompt: str, seconds: float = MEASURE_SECONDS, parent=None):
        super().__init__(parent)
        self._get_engine = get_engine
        self.kind = kind
        self.seconds = float(seconds)
        self.state = "idle"            # idle | waiting | running | done
        self.result: dict | None = None  # this session's result
        self._before: dict | None = None
        self._t_start = 0.0

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        self.prompt_label = _label(f"<b>{prompt}</b>")
        v.addWidget(self.prompt_label)
        row = QHBoxLayout()
        self.button = QPushButton("Start")
        self.button.setProperty("kind", "primary")
        self.button.setMinimumWidth(110)
        self.button.clicked.connect(lambda _=False: self.start())
        row.addWidget(self.button)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(False)
        row.addWidget(self.bar, 1)
        v.addLayout(row)
        self.result_label = _label("", DIM)
        v.addWidget(self.result_label)

    # -- control

    @guarded
    def start(self) -> None:
        eng = self._get_engine()
        try:
            eng.start_measure(self.kind, self.seconds)
        except Exception as exc:
            self._fail(str(exc) or type(exc).__name__)
            return
        self.state = "waiting"
        self._t_start = time.monotonic()
        self._before = _lookup(eng.snapshot(), self.kind)
        self.bar.setValue(0)
        self.button.setEnabled(False)
        self.button.setText("Listening...")
        self.result_label.setText("")
        self.started.emit()

    def cancel(self) -> None:
        if self.state in ("waiting", "running"):
            try:
                self._get_engine().cancel_measure()
            except Exception:
                log.exception("cancel_measure failed")
            self.state = "done" if self.result else "idle"
            self.bar.setValue(0)
            self._reset_button()

    def _reset_button(self) -> None:
        self.button.setEnabled(True)
        self.button.setText("Retry" if self.result is not None else "Start")

    def _fail(self, text: str) -> None:
        self.state = "done" if self.result else "idle"
        self.bar.setValue(0)
        self._reset_button()
        self.result_label.setText(text)
        themed(self.result_label, f"color:{BAD_COLOR};")

    def set_enabled_for_start(self, ok: bool) -> None:
        if self.state in ("idle", "done"):
            self.button.setEnabled(bool(ok))

    # -- state from the engine

    def poll(self, st) -> None:
        if self.state in ("idle", "done"):
            return
        measuring = getattr(st, "measuring", None)
        if self.state == "waiting":
            res = _lookup(st, self.kind)
            if measuring == self.kind:
                self.state = "running"
            elif res is not None and res != self._before:
                self._finish(res)       # finished between two polls
                return
            elif time.monotonic() - self._t_start > START_TIMEOUT_S + self.seconds:
                self._fail("The audio did not respond. Check that the microphone is running, then Retry.")
                return
            elif not self._get_engine().running:
                self._fail("The audio is not running. Press Back and choose another microphone.")
                return
        if self.state == "running":
            if measuring == self.kind:
                self.bar.setValue(int(max(0.0, min(1.0, float(st.measure_progress))) * 100))
            else:
                res = _lookup(st, self.kind)
                if res is None:
                    self._fail("No measurement came back. Retry.")
                else:
                    self._finish(res)

    def _finish(self, res: dict) -> None:
        self.result = res
        self.state = "done"
        self.bar.setValue(100)
        self._reset_button()
        text, color = self.describe(res)
        self.result_label.setText(text)
        themed(self.result_label, f"color:{color};")
        self.resultChanged.emit()

    def describe(self, res: dict) -> tuple[str, str]:
        if self.kind == "noise":
            floor, peak = float(res.get("floor_db", -120.0)), float(res.get("peak_db", -120.0))
            text = f"Room noise: {floor:.0f} dB (peaks up to {peak:.0f} dB)."
            warnings = recommend_calibration({"noise": res}).get("warnings", [])
            if warnings:
                return text + " " + " ".join(warnings), WARN_COLOR
            return text + " That is quiet enough.", OK_COLOR
        if not res.get("frames"):
            return ("Nothing was heard. Sing or hum louder and closer to the mic, hold the note steady, "
                    "then press Retry."), WARN_COLOR
        side = "Lowest" if self.kind == "low" else "Highest"
        return (f"{side} note: {hz_text(res['hz'])}, level {float(res.get('level_db', -120.0)):.0f} dB. "
                "Press Retry to measure again."), OK_COLOR


# ---------------------------------------------------------------------------- pages

class DevicesPage(QWizardPage):
    def __init__(self, wiz: "SetupWizard"):
        super().__init__(wiz)
        self.wiz = wiz
        host = wiz.host
        self.setTitle("Audio and MIDI devices")
        self.setSubTitle("Choose your microphone and where the notes should go.")
        v = QVBoxLayout(self)
        v.setSpacing(8)

        self.input_combo = QComboBox()
        for label, idx in host.setup_input_choices():
            self.input_combo.addItem(label, idx)
        cur = host.setup_current_input()
        i = self.input_combo.findData(cur)
        if i >= 0:
            self.input_combo.setCurrentIndex(i)
        f = QFormLayout()
        f.addRow("Microphone", self.input_combo)
        v.addLayout(f)
        driver_tip = (" Audio uses native Core Audio." if sys.platform == "darwin" else
                      " The entry shows the driver in brackets: WASAPI works everywhere, WDM-KS and ASIO can be faster.")
        self.mic_tip = _label(MIC_TIP + driver_tip, DIM)
        v.addWidget(self.mic_tip)

        box = QGroupBox("MIDI output")
        bv = QVBoxLayout(box)
        row = QHBoxLayout()
        self.port_combo = QComboBox()
        row.addWidget(self.port_combo, 1)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(lambda _=False: self._fill_ports())
        row.addWidget(self.refresh_btn)
        bv.addLayout(row)
        self.banner = AlertLabel(LOOPMIDI_HTML)
        bv.addWidget(self.banner)
        v.addWidget(box)
        self._fill_ports(wanted=host.setup_current_port())

        box = QGroupBox("Built-in sounds")
        sv = QFormLayout(box)
        on, out_idx = host.setup_sound_state()
        self.sound_check = ToggleSwitch("Use built-in sounds (play without a DAW)")
        self.sound_check.setChecked(bool(on))
        sv.addRow(self.sound_check)
        self.output_combo = QComboBox()
        self.output_combo.addItem("System default", None)
        for label, idx in host.setup_output_choices():
            self.output_combo.addItem(label, idx)
        j = self.output_combo.findData(out_idx)
        self.output_combo.setCurrentIndex(max(0, j))
        self.output_combo.setEnabled(self.sound_check.isChecked())
        self.sound_check.toggled.connect(self.output_combo.setEnabled)
        sv.addRow("Audio output", self.output_combo)
        v.addWidget(box)

        self.error_label = _label("", BAD_COLOR)
        self.error_label.hide()
        v.addWidget(self.error_label)
        v.addStretch(1)

    def _fill_ports(self, wanted=None) -> None:
        names = list(self.wiz.host.setup_port_choices())
        cur = wanted if wanted is not None else self.port_combo.currentData()
        self.port_combo.clear()
        self.port_combo.addItem(NO_PORT_TEXT, None)
        for n in names:
            self.port_combo.addItem(n, n)
        i = self.port_combo.findData(cur)
        self.port_combo.setCurrentIndex(max(0, i))
        self.banner.setVisible(not names)

    def choice(self) -> dict:
        return {"input": self.input_combo.currentData(), "input_label": self.input_combo.currentText(),
                "port": self.port_combo.currentData(), "sound": self.sound_check.isChecked(),
                "output": self.output_combo.currentData()}

    def validatePage(self) -> bool:
        idx = self.input_combo.currentData()
        err = self.wiz.host.setup_start_audio(idx)
        self.error_label.setVisible(bool(err))
        if err:
            self.error_label.setText(f"Cannot start the audio on this microphone: {err}")
            return False
        return True


class NoisePage(QWizardPage):
    def __init__(self, wiz: "SetupWizard"):
        super().__init__(wiz)
        self.setTitle("Room noise")
        self.setSubTitle("VoxMIDI measures the background noise to set the noise gate.")
        v = QVBoxLayout(self)
        self.measure = MeasureWidget(lambda: wiz.host.engine, "noise", "Stay quiet for 3 seconds, then press Start.")
        self.measure.resultChanged.connect(self.completeChanged)
        v.addWidget(self.measure)
        v.addStretch(1)

    def isComplete(self) -> bool:
        return self.measure.result is not None

    def poll(self, st) -> None:
        self.measure.poll(st)

    def leave(self) -> None:
        self.measure.cancel()


class RangePage(QWizardPage):
    def __init__(self, wiz: "SetupWizard"):
        super().__init__(wiz)
        self.setTitle("Your vocal range")
        self.setSubTitle("Two short measurements so the pitch detector can be tuned to your voice.")
        v = QVBoxLayout(self)
        v.setSpacing(14)
        get = lambda: wiz.host.engine
        self.low = MeasureWidget(get, "low", "1. Sing or hum your LOWEST comfortable note and hold it.")
        self.high = MeasureWidget(get, "high", "2. Now sing or hum your HIGHEST comfortable note and hold it.")
        self.low.resultChanged.connect(self._changed)
        self.high.resultChanged.connect(self._changed)
        self.low.started.connect(self._refresh_buttons)
        self.high.started.connect(self._refresh_buttons)
        v.addWidget(self.low)
        v.addWidget(self.high)
        v.addStretch(1)
        self._refresh_buttons()

    def _refresh_buttons(self) -> None:
        """One measurement at a time; the HIGH step opens once the LOW one has a result."""
        busy = any(m.state in ("waiting", "running") for m in (self.low, self.high))
        self.low.set_enabled_for_start(not busy)
        self.high.set_enabled_for_start(not busy and self.low.result is not None)

    def _changed(self) -> None:
        self._refresh_buttons()
        self.completeChanged.emit()

    def isComplete(self) -> bool:
        return self.low.result is not None and self.high.result is not None

    def poll(self, st) -> None:
        self.low.poll(st)
        self.high.poll(st)
        self._refresh_buttons()

    def leave(self) -> None:
        self.low.cancel()
        self.high.cancel()


class VowelsPage(QWizardPage):
    def __init__(self, wiz: "SetupWizard"):
        super().__init__(wiz)
        self.wiz = wiz
        self.setTitle("Vowels (optional)")
        self.setSubTitle("Teach the vowel meters your voice. Skip this if you do not use the vowel controls.")
        v = QVBoxLayout(self)
        v.addWidget(_label("Hold each vowel steadily for 2 seconds. Vowel samples are kept right away, "
                           "even if you cancel the wizard (reset them on the Assign tab).", DIM))
        self.rows: dict[str, tuple[QPushButton, QLabel]] = {}
        for vw in VOWELS:
            row = QHBoxLayout()
            btn = QPushButton(f"Hold '{vw}'")
            btn.setMinimumWidth(130)
            btn.clicked.connect(lambda _=False, vw=vw: self.start(vw))
            row.addWidget(btn)
            lab = _label("", DIM)
            row.addWidget(lab, 1)
            v.addLayout(row)
            self.rows[vw] = (btn, lab)
        v.addStretch(1)
        self._active: str | None = None
        self._phase = "idle"       # idle | waiting | running
        self._t_start = 0.0

    def initializePage(self) -> None:
        try:
            done = tuple(self.wiz.host.engine.snapshot().vowels_calibrated or ())
        except Exception:
            done = ()
        for vw, (btn, lab) in self.rows.items():
            lab.setText("already calibrated" if vw in done else "")

    @guarded
    def start(self, vowel: str) -> None:
        eng = self.wiz.host.engine
        btn, lab = self.rows[vowel]
        try:
            eng.calibrate_vowel(vowel, VOWEL_SECONDS)
        except Exception as exc:
            lab.setText(str(exc))
            themed(lab, f"color:{BAD_COLOR};")
            return
        self._active, self._phase, self._t_start = vowel, "waiting", time.monotonic()
        lab.setText(f"Sing '{vowel}' steadily...")
        themed(lab, f"color:{PRIMARY_TEXT}; font-weight:bold;")
        self._enable_buttons(False)

    def _enable_buttons(self, on: bool) -> None:
        for btn, _ in self.rows.values():
            btn.setEnabled(on)

    def poll(self, st) -> None:
        if self._active is None:
            return
        vw = self._active
        btn, lab = self.rows[vw]
        calibrating = getattr(st, "calibrating", None)
        if self._phase == "waiting":
            if calibrating == vw:
                self._phase = "running"
            elif time.monotonic() - self._t_start > START_TIMEOUT_S + VOWEL_SECONDS:
                lab.setText("The audio did not respond. Try again.")
                themed(lab, f"color:{BAD_COLOR};")
                self._active, self._phase = None, "idle"
                self._enable_buttons(True)
                return
        if self._phase == "running" and calibrating != vw:
            msg = str(st.calibration_message or "")
            ok = vw in tuple(st.vowels_calibrated or ())
            lab.setText(msg or ("calibrated" if ok else "not calibrated"))
            themed(lab, f"color:{OK_COLOR if ok else WARN_COLOR};")
            self._active, self._phase = None, "idle"
            self._enable_buttons(True)

    def leave(self) -> None:
        pass


class SummaryPage(QWizardPage):
    def __init__(self, wiz: "SetupWizard"):
        super().__init__(wiz)
        self.wiz = wiz
        self.rec: dict = {}
        self.setTitle("Summary")
        self.setSubTitle("This is what Apply will change. Nothing has been changed yet.")
        self.setFinalPage(True)
        v = QVBoxLayout(self)
        v.setSpacing(8)
        self.form = QFormLayout()
        self.gate_label = _label()
        self.gain_label = _label()
        self.low_label = _label()
        self.high_label = _label()
        self.form.addRow("Noise gate", self.gate_label)
        self.form.addRow("Input gain", self.gain_label)
        self.form.addRow("Lowest note", self.low_label)
        self.form.addRow("Highest note", self.high_label)
        v.addLayout(self.form)
        self.warn_label = _label("", WARN_COLOR)
        v.addWidget(self.warn_label)

        box = QGroupBox("Profile")
        bv = QVBoxLayout(box)
        self.save_check = ToggleSwitch("Save everything as a profile after applying")
        bv.addWidget(self.save_check)
        row = QHBoxLayout()
        row.addWidget(QLabel("Name"))
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g. My voice, Dynamic mic")
        self.name_edit.setMaxLength(100)
        self.name_edit.textChanged.connect(lambda t: self.save_check.setChecked(bool(t.strip())))
        row.addWidget(self.name_edit, 1)
        bv.addLayout(row)
        v.addWidget(box)
        self.error_label = _label("", BAD_COLOR)
        self.error_label.hide()
        v.addWidget(self.error_label)
        v.addStretch(1)

    def initializePage(self) -> None:
        eng = self.wiz.host.engine
        try:
            rec = dict(eng.calibration_recommendation() or {})
        except Exception as exc:
            log.exception("calibration_recommendation failed")
            rec = {"warnings": [f"Could not work out a recommendation: {exc}"]}
        self.rec = rec
        cfg = eng.config
        unchanged = "unchanged (not measured)"

        def row(label: QLabel, now: str, new: str | None) -> None:
            label.setText(f"{now}  &rarr;  <b>{new}</b>" if new is not None else f"{now}  ({unchanged})")

        row(self.gate_label, f"{eng.gate_db:.0f} dB", f"{rec['gate_db']:.0f} dB" if "gate_db" in rec else None)
        row(self.gain_label, f"{cfg.input_gain_db:+.1f} dB",
            f"{rec['input_gain_db']:+.1f} dB" if "input_gain_db" in rec else None)
        row(self.low_label, hz_text(cfg.fmin), hz_text(rec["fmin"]) if "fmin" in rec else None)
        row(self.high_label, hz_text(cfg.fmax), hz_text(rec["fmax"]) if "fmax" in rec else None)
        warns = [str(w) for w in rec.get("warnings", ())]
        self.warn_label.setText("<br>".join(warns))
        self.warn_label.setVisible(bool(warns))
        self.error_label.hide()

    def profile_name(self) -> str | None:
        if self.save_check.isChecked():
            return self.name_edit.text().strip() or ""
        return None

    def validatePage(self) -> bool:
        name = self.profile_name()
        if name is None:
            return True
        err = self.wiz.host.setup_check_profile_name(name)
        self.error_label.setVisible(bool(err))
        if err:
            self.error_label.setText(err)
            return False
        return True


# ---------------------------------------------------------------------------- wizard

class SetupWizard(QWizard):
    def __init__(self, host, parent=None, autostart_timer: bool = True):
        super().__init__(parent or host)
        self.host = host
        self.setWindowTitle("VoxMIDI setup")
        self.setWizardStyle(QWizard.WizardStyle.ClassicStyle)
        self.setOption(QWizard.WizardOption.NoBackButtonOnStartPage, True)
        self.setMinimumSize(660, 520)
        self.setButtonText(QWizard.WizardButton.FinishButton, "Apply")
        self.applied = False
        self.apply_error = ""

        self.devices_page = DevicesPage(self)
        self.noise_page = NoisePage(self)
        self.range_page = RangePage(self)
        self.vowels_page = VowelsPage(self)
        self.summary_page = SummaryPage(self)
        for pid, page in ((PAGE_DEVICES, self.devices_page), (PAGE_NOISE, self.noise_page),
                          (PAGE_RANGE, self.range_page), (PAGE_VOWELS, self.vowels_page),
                          (PAGE_SUMMARY, self.summary_page)):
            self.setPage(pid, page)

        self.setOption(QWizard.WizardOption.HaveCustomButton1, True)   # the wizard owns this button
        self.setButtonText(QWizard.WizardButton.CustomButton1, "Skip")
        self.skip_btn = self.button(QWizard.WizardButton.CustomButton1)
        self.skip_btn.setToolTip("Leave the vowels as they are.")
        self.skip_btn.clicked.connect(lambda _=False: self.next())
        self.currentIdChanged.connect(self._on_page_changed)
        self._on_page_changed(self.startId())

        self.timer = QTimer(self)
        self.timer.setInterval(POLL_MS)
        self.timer.timeout.connect(self.poll)
        self._autostart_timer = bool(autostart_timer)

    # -- plumbing

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._autostart_timer and not self.timer.isActive():
            self.timer.start()

    def _on_page_changed(self, pid: int) -> None:
        W = QWizard.WizardButton
        if pid == PAGE_VOWELS:
            self.setButtonLayout([W.CustomButton1, W.Stretch, W.BackButton, W.NextButton, W.CancelButton])
        else:
            self.setButtonLayout([W.Stretch, W.BackButton, W.NextButton, W.FinishButton, W.CancelButton])
        # leaving a page cancels whatever it was measuring
        for p in (self.noise_page, self.range_page, self.vowels_page):
            if p is not self.currentPage():
                p.leave()

    @guarded
    def poll(self) -> None:
        """Feed the engine state to the current page (a timer does this every 50 ms)."""
        page = self.currentPage()
        if page is not None and hasattr(page, "poll"):
            page.poll(self.host.engine.snapshot())

    # -- finishing

    def reject(self) -> None:
        self._cleanup()
        try:
            self.host.setup_cancelled()
        except Exception:
            log.exception("wizard cancel cleanup failed")
        super().reject()

    def accept(self) -> None:
        self._cleanup()
        try:
            self.apply_error = self.host.setup_apply(self.devices_page.choice(), self.summary_page.rec,
                                                     self.summary_page.profile_name()) or ""
            self.applied = True
        except Exception as exc:
            log.exception("applying the setup failed")
            self.apply_error = str(exc)
        super().accept()

    def _cleanup(self) -> None:
        self.timer.stop()
        for p in (self.noise_page, self.range_page, self.vowels_page):
            p.leave()
