"""Settings dialog (gear menu): devices, buffer size, latency readout, built-in sounds, pitch range
and input gain, GUI scale and theme.

A thin view over the main window's settings API (`set_*`, `apply_*`), so every change goes
the same way as the matching control in the main window. Changes apply at once; the only
exception is the GUI scale, which Qt can only apply at start-up (the dialog offers a restart).
"""

from __future__ import annotations

import logging
import sys

from PyQt6.QtCore import QLocale, QTimer
from PyQt6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
                             QLabel, QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from ..sounds.presets import PRESETS
from .guard import guarded
from .workspace import BLOCK_SIZES, UI_SCALE_MAX, UI_SCALE_MIN, latency_text
from .theme import BAD as BAD_PH, LINE, MUTED, OK as OK_PH, THEMES, current as current_theme, themed
from .theme import preset as current_preset
from .widgets import CollapsibleBox, ColourSwatches, SegmentedSwitch, ToggleSwitch, make_scroll_transparent

log = logging.getLogger(__name__)

DIM = MUTED
BAD = BAD_PH
GOOD = OK_PH
LATENCY_REFRESH_MS = 500


def _note(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    themed(lab, f"color:{DIM}; font-size:13px;")
    return lab


def _group(title: str) -> CollapsibleBox:
    """A settings group: a collapsible card (a triangle that turns 90 degrees)."""
    box = CollapsibleBox(title)
    box.setObjectName("settingsGroup")
    themed(box, f"QFrame#settingsGroup {{ background:transparent; border:1px solid {LINE}; border-radius:12px; }}")
    box.layout().setContentsMargins(14, 10, 14, 14)
    return box


def _form(box: CollapsibleBox) -> QFormLayout:
    f = QFormLayout(box.body)
    f.setContentsMargins(4, 6, 4, 0)
    f.setHorizontalSpacing(16)
    f.setVerticalSpacing(10)
    return f


class SettingsDialog(QDialog):
    def __init__(self, host, parent=None, autostart_timer: bool = True):
        super().__init__(parent or host)
        self.host = host
        self.setWindowTitle("VoxMIDI settings")
        self.setMinimumWidth(620)
        self._loading = True
        outer = QVBoxLayout(self)
        outer.setSpacing(12)
        outer.setContentsMargins(20, 16, 20, 16)
        inner = QWidget()
        v = QVBoxLayout(inner)
        v.setContentsMargins(0, 0, 6, 0)
        v.setSpacing(12)
        v.addWidget(self._build_audio())
        v.addWidget(self._build_latency())
        v.addWidget(self._build_builtin())
        v.addWidget(self._build_pitch())
        v.addWidget(self._build_display())
        v.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        make_scroll_transparent(scroll)
        outer.addWidget(scroll, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        self.close_button = buttons.button(QDialogButtonBox.StandardButton.Close)
        outer.addWidget(buttons)
        self.resize(680, 720)
        self._loading = False

        self.latency_timer = QTimer(self)
        self.latency_timer.setInterval(LATENCY_REFRESH_MS)
        self.latency_timer.timeout.connect(self.refresh_latency)
        self._autostart_timer = bool(autostart_timer)
        self.refresh_latency()

    # -- construction -----------------------------------------------------------

    def _build_audio(self) -> CollapsibleBox:
        host = self.host
        box = _group("Audio input and MIDI")
        f = _form(box)
        self.input_combo = QComboBox()
        for label, idx in host.setup_input_choices():
            self.input_combo.addItem(label, idx)
        self.input_combo.setCurrentIndex(max(0, self.input_combo.findData(host.setup_current_input())))
        self.input_combo.currentIndexChanged.connect(self._on_input)
        f.addRow("Input device", self.input_combo)

        self.exclusive_check = ToggleSwitch("Exclusive mode (WASAPI)")
        self.exclusive_check.setChecked(host.exclusive_check.isChecked())
        self.exclusive_check.toggled.connect(self._on_exclusive)
        if sys.platform != "darwin":
            f.addRow("", self.exclusive_check)
        else:
            self.exclusive_check.hide()

        self.buffer_combo = SegmentedSwitch()
        for n in BLOCK_SIZES:
            self.buffer_combo.addItem(str(n), n)
        cur = int(host.engine.config.blocksize)
        if self.buffer_combo.findData(cur) < 0:
            self.buffer_combo.addItem(str(cur), cur)
        self.buffer_combo.setCurrentIndex(self.buffer_combo.findData(cur))
        self.buffer_combo.setToolTip("Smaller = lower latency but more risk of crackles. "
                                     "A running engine is restarted to apply it.")
        self.buffer_combo.currentIndexChanged.connect(self._on_buffer)
        f.addRow("Buffer size (samples)", self.buffer_combo)
        f.addRow("", _note("Applies when the engine restarts - it is restarted now if it is running."))

        self.port_combo = QComboBox()
        self.port_combo.addItem(host.port_combo.itemText(0), None)
        for i in range(1, host.port_combo.count()):
            self.port_combo.addItem(host.port_combo.itemText(i), host.port_combo.itemData(i))
        self.port_combo.setCurrentIndex(max(0, self.port_combo.findData(host.port_combo.currentData())))
        self.port_combo.currentIndexChanged.connect(self._on_port)
        row = QHBoxLayout()
        row.addWidget(self.port_combo, 1)
        self.refresh_ports_btn = QPushButton("Refresh")
        self.refresh_ports_btn.clicked.connect(self._on_refresh_ports)
        row.addWidget(self.refresh_ports_btn)
        f.addRow("MIDI output", row)
        return box

    def _build_latency(self) -> CollapsibleBox:
        box = _group("Latency")
        v = QVBoxLayout(box.body)
        self.latency_label = QLabel("")
        self.latency_label.setWordWrap(True)
        v.addWidget(self.latency_label)
        return box

    def _build_builtin(self) -> CollapsibleBox:
        host = self.host
        box = _group("Built-in sounds")
        f = _form(box)
        self.sound_check = ToggleSwitch("Use built-in sounds")
        self.sound_check.setChecked(host.sound_check.isChecked())
        self.sound_check.toggled.connect(self._on_sound)
        f.addRow("", self.sound_check)

        self.output_combo = QComboBox()
        self.output_combo.addItem("System default", None)
        for label, idx in host.setup_output_choices():
            self.output_combo.addItem(label, idx)
        self.output_combo.setCurrentIndex(max(0, self.output_combo.findData(host._output_device)))
        self.output_combo.currentIndexChanged.connect(self._on_output)
        f.addRow("Audio output", self.output_combo)

        prefs = host._sound_prefs
        self.melody_combo = QComboBox()
        self.chord_combo = QComboBox()
        for name in PRESETS:
            self.melody_combo.addItem(name, name)
            self.chord_combo.addItem(name, name)
        self.melody_combo.setCurrentIndex(max(0, self.melody_combo.findData(prefs["melody"])))
        self.chord_combo.setCurrentIndex(max(0, self.chord_combo.findData(prefs["chords"])))
        self.melody_combo.currentIndexChanged.connect(lambda *_: self._on_preset("melody", self.melody_combo))
        self.chord_combo.currentIndexChanged.connect(lambda *_: self._on_preset("chords", self.chord_combo))
        f.addRow("Melody sound", self.melody_combo)
        f.addRow("Chord sound", self.chord_combo)

        row = QHBoxLayout()
        row.setSpacing(20)
        self.part_checks: dict[str, ToggleSwitch] = {}
        for part, text in (("melody", "Melody"), ("chords", "Chords"), ("drums", "Drums")):
            c = ToggleSwitch(text)
            c.setChecked(bool(prefs["parts"].get(part, True)))
            c.toggled.connect(lambda on, part=part: self._on_part(part, on))
            self.part_checks[part] = c
            row.addWidget(c)
        row.addStretch(1)
        f.addRow("Play", row)
        self.sound_error = QLabel("")
        self.sound_error.setWordWrap(True)
        themed(self.sound_error, f"color:{BAD};")
        self.sound_error.hide()
        f.addRow("", self.sound_error)
        return box

    def _build_pitch(self) -> CollapsibleBox:
        host = self.host
        cfg = host.engine.config
        box = _group("Pitch range and input gain")
        f = _form(box)
        self.fmin_spin = QSpinBox()
        self.fmax_spin = QSpinBox()
        for sp, lo, hi, val in ((self.fmin_spin, 40, 400, cfg.fmin), (self.fmax_spin, 80, 4000, cfg.fmax)):
            sp.setLocale(QLocale.c())
            sp.setRange(lo, hi)
            sp.setSuffix(" Hz")
            sp.setValue(int(round(val)))
        self.fmin_spin.setToolTip("Lowest pitch tracked (40-400 Hz). A higher value makes note-on faster.")
        self.fmax_spin.setToolTip("Highest pitch tracked (at least twice the lowest, at most 4000 Hz).")
        f.addRow("Lowest pitch", self.fmin_spin)
        f.addRow("Highest pitch", self.fmax_spin)
        row = QHBoxLayout()
        self.range_btn = QPushButton("Apply range")
        self.range_btn.clicked.connect(self._on_apply_range)
        row.addWidget(self.range_btn)
        self.range_label = QLabel("")
        self.range_label.setWordWrap(True)
        row.addWidget(self.range_label, 1)
        f.addRow("", row)

        self.gain_spin = QDoubleSpinBox()
        self.gain_spin.setLocale(QLocale.c())
        self.gain_spin.setRange(-12.0, 30.0)
        self.gain_spin.setDecimals(1)
        self.gain_spin.setSingleStep(0.5)
        self.gain_spin.setSuffix(" dB")
        self.gain_spin.setValue(float(cfg.input_gain_db))
        self.gain_spin.setToolTip("Software gain before analysis. The setup wizard sets it for you.")
        self.gain_spin.valueChanged.connect(self._on_gain)
        f.addRow("Input gain", self.gain_spin)
        self.gain_label = QLabel("")
        self.gain_label.setWordWrap(True)
        themed(self.gain_label, f"color:{BAD};")
        self.gain_label.hide()
        f.addRow("", self.gain_label)
        return box

    def _build_display(self) -> CollapsibleBox:
        host = self.host
        box = _group("Appearance")
        f = _form(box)
        self.scale_spin = QSpinBox()
        self.scale_spin.setLocale(QLocale.c())
        self.scale_spin.setRange(UI_SCALE_MIN, UI_SCALE_MAX)
        self.scale_spin.setSingleStep(5)
        self.scale_spin.setSuffix(" %")
        self.scale_spin.setValue(host.ui_scale())
        self.scale_spin.setToolTip("Size of the whole window, 100-200 %. A scale above 150 % needs a large screen.")
        self.scale_spin.valueChanged.connect(self._on_scale)
        f.addRow("GUI scale", self.scale_spin)
        self.scale_note = _note("")
        f.addRow("", self.scale_note)
        self.theme_combo = SegmentedSwitch()
        for t in THEMES:
            self.theme_combo.addItem(t, t)
        self.theme_combo.setCurrentIndex(max(0, self.theme_combo.findData(current_theme())))
        self.theme_combo.currentIndexChanged.connect(self._on_theme)
        f.addRow("Theme", self.theme_combo)
        self.colour_swatches = ColourSwatches()
        self.colour_swatches.setCurrentPreset(current_preset())
        self.colour_swatches.presetChanged.connect(self._on_preset_colour)
        f.addRow("Colour", self.colour_swatches)
        self.motion_check = ToggleSwitch("Reduce motion")
        self.motion_check.setChecked(host.reduce_motion())
        self.motion_check.setToolTip("Turn off every animation (switches, sliders, pop-ins): all changes are "
                                     "instant. Use this if the interface ever feels laggy.")
        self.motion_check.toggled.connect(self._on_motion)
        f.addRow("", self.motion_check)
        f.addRow("", _note("Off by default. Needs no restart."))
        self.live_check = ToggleSwitch("Bounce on notes and pads")
        self.live_check.setChecked(host.live_motion())
        self.live_check.setToolTip("The note name pops when the note changes and a pad springs when it is hit. "
                                   "Pretty, but it repaints at every note, so it is off by default.")
        self.live_check.toggled.connect(self._on_live)
        self.live_check.setEnabled(not host.reduce_motion())  # Reduce motion overrides it
        f.addRow("", self.live_check)
        self._sync_scale_note()
        return box

    # -- timer / latency ----------------------------------------------------------

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._autostart_timer and not self.latency_timer.isActive():
            self.latency_timer.start()

    def hideEvent(self, event) -> None:
        self.latency_timer.stop()
        super().hideEvent(event)

    @guarded
    def refresh_latency(self) -> None:
        eng = self.host.engine
        self.latency_label.setText(latency_text(eng.snapshot(), bool(eng.running)))

    # -- slots ---------------------------------------------------------------------

    @guarded
    def _on_input(self, *_) -> None:
        if not self._loading:
            self.host.set_input_device(self.input_combo.currentData())

    @guarded
    def _on_exclusive(self, on: bool) -> None:
        self.host.set_exclusive(on)

    @guarded
    def _on_buffer(self, *_) -> None:
        if self._loading:
            return
        try:
            self.host.set_blocksize(int(self.buffer_combo.currentData()))
        except ValueError as exc:
            self.host.show_error(str(exc))

    @guarded
    def _on_port(self, *_) -> None:
        if not self._loading:
            self.host.set_port(self.port_combo.currentData())

    @guarded
    def _on_refresh_ports(self, *_) -> None:
        host = self.host
        host._refresh_ports()
        cur = host.port_combo.currentData()
        self.port_combo.blockSignals(True)
        self.port_combo.clear()
        self.port_combo.addItem(host.port_combo.itemText(0), None)
        for i in range(1, host.port_combo.count()):
            self.port_combo.addItem(host.port_combo.itemText(i), host.port_combo.itemData(i))
        self.port_combo.setCurrentIndex(max(0, self.port_combo.findData(cur)))
        self.port_combo.blockSignals(False)

    @guarded
    def _on_sound(self, on: bool) -> None:
        if self._loading:
            return
        self.host.set_builtin_sound(on)
        ok = self.host.sound_check.isChecked() == bool(on)
        if not ok:      # the engine refused (no output device, ...): show why and put the box back
            self.sound_error.setText(str(getattr(self.host, "_sound_error", "") or "Built-in sound could not start."))
            self.sound_error.show()
            self.sound_check.blockSignals(True)
            self.sound_check.setChecked(self.host.sound_check.isChecked())
            self.sound_check.blockSignals(False)
        else:
            self.sound_error.hide()

    @guarded
    def _on_output(self, *_) -> None:
        if not self._loading:
            self.host.set_output_device(self.output_combo.currentData())

    @guarded
    def _on_preset(self, which: str, combo: QComboBox) -> None:
        if not self._loading:
            self.host.set_sound_preset(which, str(combo.currentData()))

    @guarded
    def _on_part(self, part: str, on: bool) -> None:
        if not self._loading:
            self.host.set_sound_part(part, bool(on))

    @guarded
    def _on_apply_range(self, *_) -> None:
        err = self.host.apply_pitch_range(self.fmin_spin.value(), self.fmax_spin.value())
        if err:
            self.range_label.setText(err)
            themed(self.range_label, f"color:{BAD};")
        else:
            self.range_label.setText("Applied.")
            themed(self.range_label, f"color:{GOOD};")

    @guarded
    def _on_gain(self, value: float) -> None:
        if self._loading:
            return
        err = self.host.apply_input_gain(float(value))
        self.gain_label.setText(err)
        self.gain_label.setVisible(bool(err))

    def _sync_scale_note(self) -> None:
        if self.host.ui_scale_pending():
            self.scale_note.setText(f"Applies after restart ({self.scale_spin.value()} %).")
        else:
            self.scale_note.setText("Applies after restart.")

    @guarded
    def _on_scale(self, value: int) -> None:
        if self._loading:
            return
        self.host.set_ui_scale(int(value))
        self._sync_scale_note()

    @guarded
    def _on_live(self, on: bool) -> None:
        if not self._loading:
            self.host.set_live_motion(bool(on))

    @guarded
    def _on_motion(self, on: bool) -> None:
        self.live_check.setEnabled(not on)
        if not self._loading:
            self.host.set_reduce_motion(bool(on))

    @guarded
    def _on_theme(self, *_) -> None:
        if not self._loading:
            self.host.set_theme(str(self.theme_combo.currentData()))

    @guarded
    def _on_preset_colour(self, name: str) -> None:
        if not self._loading:
            self.host.set_preset(str(name))

    # -- closing --------------------------------------------------------------------

    def done(self, result: int) -> None:
        self.latency_timer.stop()
        super().done(result)
        try:
            if self.host.ui_scale_pending():
                if self.host._confirm("GUI scale", f"The new GUI scale ({self.host.ui_scale()} %) applies after "
                                      "a restart. Restart VoxMIDI now?"):
                    self.host.restart_app()
        except Exception:
            log.exception("could not offer the restart")
