"""Trigger widgets: take dots, Train-tab cards and Play-tab pads.

Everything here is a dumb view: the window feeds it TriggerInfo records and
engine state, and listens to the signals. No widget talks to the engine.
"""

from __future__ import annotations

import time

from PyQt6.QtCore import QLocale, QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QLinearGradient, QPainter, QPen
from PyQt6.QtWidgets import (QAbstractButton, QComboBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton,
                             QSizePolicy, QSpinBox, QVBoxLayout, QWidget)

from ..midi.gm import GM_DRUMS, drum_label
from ..sounds.kit import KIT_SOUNDS
from ..triggers.bank import MAX_TAKES
from . import theme
from .guard import guarded
from .motion import SPRING, MotionValue, live_enabled
from .theme import LINE, MUTED, fill_panel, opaque_on_panel, qcolor, themed
from .widgets import SegmentedSwitch, draw_glyph

PAD_DECAY_S = 0.15
VELOCITY_MODES_UI = (("Dynamic", "dynamic"), ("Fixed", "fixed"))
CUSTOM_NOTE_TEXT = "Other note (use the number)"
OUTPUTS_UI = (("MIDI", "midi"), ("Sound", "sound"), ("Both", "both"))
DEFAULT_SAMPLE_TEXT = "Default for note"


def sample_label(name: str) -> str:
    return name.replace("_", " ")
PAD_RADIUS = 12.0


def trigger_color(index: int = 0) -> QColor:
    """Triggers and pads are drawn in the secondary role colour (all of them: the name tells them apart)."""
    return qcolor("secondary")


class TakeDots(QWidget):
    """MAX_TAKES small circles; the first `lit` of them are filled."""

    def __init__(self, parent=None, count: int = MAX_TAKES):
        super().__init__(parent)
        self.count = count
        self.lit = 0
        self._recording = False
        opaque_on_panel(self)
        self.setFixedHeight(20)
        self.setMinimumWidth(count * 18)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        return QSize(self.count * 18, 20)

    def set_state(self, lit: int, color: QColor | None = None, recording: bool = False) -> None:
        """`color` is accepted for compatibility: the dots are always drawn in the live secondary colour."""
        lit = max(0, min(self.count, int(lit)))
        if (lit, bool(recording)) != (self.lit, self._recording):
            self.lit, self._recording = lit, bool(recording)
            self.update()

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            fill_panel(p, event)
            d, gap = 13.0, 5.0
            y = (self.height() - d) / 2.0
            for i in range(self.count):
                r = QRectF(2 + i * (d + gap), y, d, d)
                if i < self.lit:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(qcolor("secondary"))
                else:
                    pen = qcolor("primary") if (self._recording and i == self.lit) else qcolor("faint")
                    p.setPen(QPen(pen, 1.5))
                    p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(r)
        finally:
            p.end()


class TriggerCard(QFrame):
    """One row of the Train tab: name, note, velocity mode, take dots and action buttons."""

    nameCommitted = pyqtSignal(int, str)
    noteChanged = pyqtSignal(int, int)
    velocityChanged = pyqtSignal(int, str)
    outputChanged = pyqtSignal(int, str)      # "midi" | "sound" | "both"
    sampleChanged = pyqtSignal(int, object)   # kit sound name, or None = the General MIDI default for the note
    recordClicked = pyqtSignal(int)
    clearClicked = pyqtSignal(int)
    deleteClicked = pyqtSignal(int)

    def __init__(self, tid: int, index: int, parent=None):
        super().__init__(parent)
        self.tid = int(tid)
        self._name = ""
        self._takes = 0
        self._training = False
        self.setObjectName("triggerCard")
        self._set_border(False)

        v = QVBoxLayout(self)
        v.setContentsMargins(16, 12, 16, 12)
        v.setSpacing(10)

        row = QHBoxLayout()
        row.setSpacing(10)
        swatch = QLabel()
        swatch.setFixedSize(12, 12)
        themed(swatch, "background:@secondary@; border-radius:6px;")
        row.addWidget(swatch)
        self.name_edit = QLineEdit()
        self.name_edit.setMaxLength(40)
        self.name_edit.setPlaceholderText("Trigger name")
        self.name_edit.setMinimumWidth(110)
        self.name_edit.setToolTip("Name of this trigger (shown on its pad).")
        self.name_edit.editingFinished.connect(self._on_name_finished)
        row.addWidget(self.name_edit, 2)

        self.note_combo = QComboBox()
        for n in sorted(GM_DRUMS):
            self.note_combo.addItem(drum_label(n), n)
        self.note_combo.addItem(CUSTOM_NOTE_TEXT, -1)
        self.note_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.note_combo.setMinimumContentsLength(18)
        self.note_combo.setToolTip("MIDI note sent when this sound is recognised (General MIDI drum names).")
        self.note_combo.currentIndexChanged.connect(self._on_combo_changed)
        row.addWidget(self.note_combo, 3)
        self.note_spin = QSpinBox()
        self.note_spin.setLocale(QLocale.c())
        self.note_spin.setRange(0, 127)
        self.note_spin.setFixedWidth(84)
        self.note_spin.setToolTip("Any MIDI note number 0-127.")
        self.note_spin.valueChanged.connect(self._on_note_spin)
        row.addWidget(self.note_spin)

        self.velocity_combo = SegmentedSwitch()
        for label, data in VELOCITY_MODES_UI:
            self.velocity_combo.addItem(label, data)
        self.velocity_combo.setToolTip("Dynamic: velocity follows how loud the hit is.\n"
                                       "Fixed: always full velocity.")
        self.velocity_combo.currentIndexChanged.connect(self._on_velocity)
        row.addWidget(self.velocity_combo)
        v.addLayout(row)

        row = QHBoxLayout()
        row.setSpacing(10)
        lab = QLabel("Output")
        lab.setToolTip("Where a hit goes: your DAW (MIDI), the built-in drum kit, or both.")
        row.addWidget(lab)
        self.output_combo = SegmentedSwitch()
        for label, data in OUTPUTS_UI:
            self.output_combo.addItem(label, data)
        self.output_combo.setToolTip("MIDI: note to your DAW only.\n"
                                     "Sound: the built-in kit only (turn it on in the Play tab).\n"
                                     "Both: MIDI and the built-in kit.")
        self.output_combo.currentIndexChanged.connect(self._on_output)
        row.addWidget(self.output_combo)
        lab = QLabel("Sound")
        lab.setToolTip("Which built-in kit sound this trigger plays.")
        row.addSpacing(8)
        row.addWidget(lab)
        self.sample_combo = QComboBox()
        self.sample_combo.addItem(DEFAULT_SAMPLE_TEXT, None)
        for name in KIT_SOUNDS:
            self.sample_combo.addItem(sample_label(name), name)
        self.sample_combo.setToolTip("Default for note: the General MIDI kit sound for this trigger's MIDI note.\n"
                                     "Or pick any sound of the built-in kit.")
        self.sample_combo.currentIndexChanged.connect(self._on_sample)
        row.addWidget(self.sample_combo)
        row.addStretch(1)
        v.addLayout(row)

        row = QHBoxLayout()
        row.setSpacing(10)
        self.dots = TakeDots()
        row.addWidget(self.dots)
        self.takes_label = QLabel("")
        themed(self.takes_label, f"color:{MUTED};")
        row.addWidget(self.takes_label, 1)
        self.record_btn = QPushButton("Record")
        self.record_btn.setProperty("kind", "primary")
        self.record_btn.setMinimumWidth(96)
        self.record_btn.clicked.connect(lambda _=False: self.recordClicked.emit(self.tid))
        row.addWidget(self.record_btn)
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.setToolTip("Delete this trigger's recorded takes (keeps the trigger).")
        self.clear_btn.clicked.connect(lambda _=False: self.clearClicked.emit(self.tid))
        row.addWidget(self.clear_btn)
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setToolTip("Remove this trigger.")
        self.delete_btn.clicked.connect(lambda _=False: self.deleteClicked.emit(self.tid))
        row.addWidget(self.delete_btn)
        v.addLayout(row)

    @property
    def color(self) -> QColor:
        return trigger_color()

    def _set_border(self, training: bool) -> None:
        edge = "@primary@" if training else LINE
        themed(self, f"QFrame#triggerCard {{ background:transparent; border:1px solid {edge};"
                     f" border-radius:12px; }}")

    # -- user edits -----------------------------------------------------------

    @guarded
    def _on_name_finished(self) -> None:
        text = self.name_edit.text().strip()
        if not text:
            self.name_edit.setText(self._name)  # a trigger always has a name
            return
        if text != self._name:
            self._name = text
            self.nameCommitted.emit(self.tid, text)

    @guarded
    def _on_combo_changed(self, index: int) -> None:
        n = self.note_combo.itemData(index)
        if isinstance(n, int) and n >= 0:
            self.note_spin.setValue(n)

    @guarded
    def _on_note_spin(self, value: int) -> None:
        self._sync_combo(int(value))
        self.noteChanged.emit(self.tid, int(value))

    @guarded
    def _on_velocity(self, *_) -> None:
        self.velocityChanged.emit(self.tid, str(self.velocity_combo.currentData()))

    @guarded
    def _on_output(self, *_) -> None:
        self.sample_combo.setEnabled(self.output_combo.currentData() != "midi")
        self.outputChanged.emit(self.tid, str(self.output_combo.currentData()))

    @guarded
    def _on_sample(self, *_) -> None:
        self.sampleChanged.emit(self.tid, self.sample_combo.currentData())

    def _sync_combo(self, note: int) -> None:
        i = self.note_combo.findData(note)
        self.note_combo.blockSignals(True)
        self.note_combo.setCurrentIndex(i if i >= 0 else self.note_combo.count() - 1)
        self.note_combo.blockSignals(False)

    # -- state ----------------------------------------------------------------

    def update_info(self, info, training: bool, live_takes: int, running: bool) -> None:
        """Mirror engine state without firing the edit signals."""
        self._name = info.name
        if not self.name_edit.hasFocus() and self.name_edit.text() != info.name:
            self.name_edit.setText(info.name)
        if not self.note_spin.hasFocus() and self.note_spin.value() != info.note:
            self.note_spin.blockSignals(True)
            self.note_spin.setValue(int(info.note))
            self.note_spin.blockSignals(False)
        self._sync_combo(int(info.note))
        i = self.velocity_combo.findData(info.velocity_mode)
        if i >= 0 and i != self.velocity_combo.currentIndex():
            self.velocity_combo.blockSignals(True)
            self.velocity_combo.setCurrentIndex(i)
            self.velocity_combo.blockSignals(False)

        out = getattr(info, "output", "midi")
        i = self.output_combo.findData(out)
        if i >= 0 and i != self.output_combo.currentIndex():
            self.output_combo.blockSignals(True)
            self.output_combo.setCurrentIndex(i)
            self.output_combo.blockSignals(False)
        self.sample_combo.setEnabled(out != "midi")
        i = self.sample_combo.findData(getattr(info, "sample", None))
        if i >= 0 and i != self.sample_combo.currentIndex():
            self.sample_combo.blockSignals(True)
            self.sample_combo.setCurrentIndex(i)
            self.sample_combo.blockSignals(False)

        takes = live_takes if training else int(info.takes)
        self._takes, self._training = takes, bool(training)
        self.dots.set_state(takes, self.color, recording=training)
        if training:
            self.takes_label.setText(f"Recording {takes}/{MAX_TAKES} - repeat the sound")
            themed(self.takes_label, "color:@primary_text@; font-weight:bold;")
        else:
            self.takes_label.setText(f"{takes}/{MAX_TAKES} takes" if takes else "no takes yet")
            themed(self.takes_label, f"color:{MUTED};")
        self._set_border(training)

        self.record_btn.setText("Stop" if training else ("Re-record" if takes else "Record"))
        self.record_btn.setEnabled(bool(running or training))
        self.record_btn.setToolTip("Stop recording." if training else
                                   ("Record 12 new takes of this sound (replaces the old ones)." if running
                                    else "Press Start first"))
        self.clear_btn.setEnabled(takes > 0 and not training)
        self.delete_btn.setEnabled(True)


class TriggerPad(QWidget):
    """A Play-tab pad: a raised rounded square. The name sits bottom-left in the secondary colour, the MIDI note
    number small and faint top-right. A hit lights it up: the fill rises with the velocity, then decays, and the
    pad springs (scale 1.06 back to 1) when "Bounce on notes and pads" is on."""

    INSET = 3.0     # room for the spring overshoot inside the widget

    def __init__(self, info, index: int, parent=None):
        super().__init__(parent)
        self.tid = info.id
        self.name = info.name
        self.note = info.note
        self.takes = info.takes
        self.level = 0.0      # 0..1, what is drawn now
        self.velocity = 0     # last hit velocity (kept after the flash for reading)
        self._peak = 0.0
        self._t0 = 0.0
        self._spring = MotionValue(self, 1.0, lambda _v: self.update())
        self._tl_key: tuple = ()
        self._tl: tuple = ()
        opaque_on_panel(self)
        self.setMinimumSize(70, 58)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._refresh_tip()

    @property
    def color(self) -> QColor:
        return trigger_color()

    def set_info(self, info) -> None:
        if (info.name, info.note, info.takes) != (self.name, self.note, self.takes):
            self.name, self.note, self.takes = info.name, info.note, info.takes
            self._refresh_tip()
            self.update()

    def _refresh_tip(self) -> None:
        tip = f"{self.name}: {drum_label(self.note)}"
        if not self.takes:
            tip += "\nNot trained yet - record takes on the Train tab."
        self.setToolTip(tip)

    @property
    def lit(self) -> bool:
        return self.level > 0.0

    def hit(self, velocity: int, now: float | None = None) -> None:
        self.velocity = int(velocity)
        self._peak = max(0.2, min(1.0, velocity / 127.0))
        self._t0 = time.monotonic() if now is None else now
        self.level = self._peak
        if live_enabled():
            self._spring.animate(1.0, 380, SPRING, start=1.06)    # the flash springs: 1.06 -> 1
        self.update()

    def tick(self, now: float | None = None) -> bool:
        """Advance the decay; returns True while still lit."""
        if self.level <= 0.0:
            return False
        now = time.monotonic() if now is None else now
        k = 1.0 - (now - self._t0) / PAD_DECAY_S
        self.level = self._peak * k if k > 0.0 else 0.0
        if not self._spring.running or self.level <= 0.0:
            self.update()               # a running spring repaints the pad on its own frames
        return self.level > 0.0

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            fill_panel(p, event)
            p.setOpacity(1.0 if self.isEnabled() else 0.4)
            r = QRectF(self.INSET, self.INSET, self.width() - 2 * self.INSET, self.height() - 2 * self.INSET - 1.5)
            s = self._spring.value
            if s != 1.0:
                c = r.center()
                p.translate(c)
                p.scale(s, s)
                p.translate(-c)
            trained = self.takes > 0
            dark = theme.current() == "Dark"
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor("shadow"))
            p.drawRoundedRect(r.translated(0, 1.8), PAD_RADIUS, PAD_RADIUS)
            grad = QLinearGradient(0, r.top(), 0, r.bottom())
            raised = qcolor("raised")
            grad.setColorAt(0.0, raised.lighter(108) if dark else raised)
            grad.setColorAt(1.0, raised.darker(105))
            p.setBrush(grad)
            p.setPen(QPen(qcolor("line"), 1.0))
            p.drawRoundedRect(r, PAD_RADIUS, PAD_RADIUS)
            if dark:
                p.setPen(QPen(qcolor("highlight"), 1.0))
                p.drawLine(QPointF(r.left() + PAD_RADIUS, r.top() + 1.0), QPointF(r.right() - PAD_RADIUS, r.top() + 1.0))
            if self.level > 0.0:
                fill = QColor(self.color)
                fill.setAlphaF(min(1.0, 0.35 + 0.65 * self.level))
                h = r.height() * self.level
                p.save()
                p.setClipRect(QRectF(r.left(), r.bottom() - h, r.width(), h))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(fill)
                p.drawRoundedRect(r, PAD_RADIUS, PAD_RADIUS)
                p.restore()
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(self.color, 2))
                p.drawRoundedRect(r, PAD_RADIUS, PAD_RADIUS)

            # Text is bright on the idle pad and dark where the fill covers it, so it stays readable mid-flash.
            fill_top = r.bottom() - r.height() * self.level
            if self.level > 0.0:
                p.save()
                p.setClipRect(QRectF(r.left(), r.top(), r.width(), max(0.0, fill_top - r.top())))
                self._draw_texts(p, r, trained, False)
                p.restore()
                p.save()
                p.setClipRect(QRectF(r.left(), fill_top, r.width(), r.bottom() - fill_top))
                self._draw_texts(p, r, trained, True)
                p.restore()
            else:
                self._draw_texts(p, r, trained, False)
        finally:
            p.end()

    def _text_layout(self, r: QRectF) -> tuple:
        """Fonts, metrics and elided strings of the pad, re-worked only when its size or labels change."""
        m = 11
        w = int(r.width()) - 2 * m
        trained = self.takes > 0
        key = (w, self.name, self.note, trained)
        if key != self._tl_key:
            f = QFont(self.font())
            f.setWeight(QFont.Weight.DemiBold)
            f.setPixelSize(14)
            fm = QFontMetrics(f)
            f2 = QFont(self.font())
            f2.setPixelSize(11)
            f2.setWeight(QFont.Weight.DemiBold)
            fm2 = QFontMetrics(f2)
            self._tl = (f, fm.height(), fm.elidedText(self.name, Qt.TextElideMode.ElideRight, w), f2, fm2.height(),
                        str(self.note), "untrained" if not trained else "", m, w)
            self._tl_key = key
        return self._tl

    def _draw_texts(self, p: QPainter, r: QRectF, trained: bool, on_fill: bool) -> None:
        f, fh, name, f2, f2h, note, hint, m, w = self._text_layout(r)
        on = qcolor("on_secondary")
        name_color = on if on_fill else (qcolor("secondary_text") if trained else qcolor("muted"))
        small = on if on_fill else qcolor("faint")
        p.setFont(f)
        p.setPen(name_color)
        p.drawText(QRectF(r.left() + m, r.bottom() - fh - 9, w, fh), int(Qt.AlignmentFlag.AlignLeft), name)
        p.setFont(f2)
        p.setPen(small)
        p.drawText(QRectF(r.left() + m, r.top() + 8, w, f2h), int(Qt.AlignmentFlag.AlignRight), note)
        if hint:
            p.drawText(QRectF(r.left() + m, r.top() + 8, w, f2h), int(Qt.AlignmentFlag.AlignLeft), hint)


class AddPad(QAbstractButton):
    """The dashed "+" slot after the last pad: click to add a sound (a trigger)."""

    def __init__(self, text: str = "Add a sound", parent=None):
        super().__init__(parent)
        self.setText(text)
        self._hover = False
        opaque_on_panel(self)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumSize(70, 58)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)

    def enterEvent(self, event) -> None:
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = False
        self.update()
        super().leaveEvent(event)

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            fill_panel(p, event)
            if not self.isEnabled():
                p.setOpacity(0.4)
            r = QRectF(3.0, 3.0, self.width() - 6.0, self.height() - 7.5)
            if self._hover:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(qcolor("secondary_weak"))
                p.drawRoundedRect(r, PAD_RADIUS, PAD_RADIUS)
            pen = QPen(qcolor("secondary") if self._hover else qcolor("faint"), 1.4, Qt.PenStyle.CustomDashLine)
            pen.setDashPattern([3.5, 3.5])
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(r, PAD_RADIUS, PAD_RADIUS)
            col = qcolor("secondary_text") if self._hover else qcolor("muted")
            tall = r.height() >= 74
            draw_glyph(p, "plus", r.center().x(), r.center().y() - (8 if tall else 0), 20 if tall else 16, col, 1.8)
            if tall:
                f = QFont(self.font())
                f.setPixelSize(12)
                f.setWeight(QFont.Weight.DemiBold)
                p.setFont(f)
                p.setPen(col)
                p.drawText(QRectF(r.left(), r.center().y() + 8, r.width(), 18), int(Qt.AlignmentFlag.AlignCenter),
                           self.text())
            if self.hasFocus():
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(qcolor("primary_text"), 1.4))
                p.drawRoundedRect(r.adjusted(-1.5, -1.5, 1.5, 1.5), PAD_RADIUS + 1.5, PAD_RADIUS + 1.5)
        finally:
            p.end()
