"""Expression widgets: the Play-tab expression cluster (four round meters) and the Assign tab.

Everything here is a dumb view: the window feeds it engine state and listens to the signals. No widget talks
to the engine.
"""

from __future__ import annotations

import functools
import math

from PyQt6.QtCore import QLocale, QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import (QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel, QMenu, QPushButton, QSizePolicy,
                             QSpinBox, QVBoxLayout, QWidget)

from ..expression.trackers import DEFAULT_CONFIGS, TRACKERS, VOWELS
from . import theme
from .guard import guarded
from .theme import (LINE, MUTED, OK, OK_WEAK, PRIMARY_TEXT, TEXT as TEXT_HEX, fill_panel, opaque_on_panel, qcolor,
                    themed)
from .widgets import SegmentedSwitch, ToggleSwitch, draw_glyph

# which colour role each tracker is drawn in: vowels in primary, the envelope in warm
TRACKER_ROLES = {"aaa": "primary", "ooo": "primary", "eee": "primary", "env": "warm"}
TRACKER_TITLES = {"aaa": "aaa", "ooo": "ooo", "eee": "eee", "env": "env (loudness)"}
ARC_STEP = 0.005         # the live arc repaints only when the level moved by at least 0.5 %

HELP_TEXT = ("Turn a tracker on, press Learn, then in FL Studio right-click the knob you want -> "
             "Link to controller, and press Learn again. Calibrate each vowel by holding it for 2 seconds.")
NO_CALIBRATION_TEXT = "No calibration yet. Press Start, then Calibrate and hold the vowel for 2 seconds."


def _spin(lo: int, hi: int, value: int, suffix: str = "", width: int = 0) -> QSpinBox:
    sp = QSpinBox()
    sp.setLocale(QLocale.c())     # a Thai OS locale would draw Thai numerals
    sp.setRange(lo, hi)
    sp.setValue(value)
    if suffix:
        sp.setSuffix(suffix)
    if width:
        sp.setFixedWidth(width)
    return sp


def _quiet(widget, setter, value) -> None:
    widget.blockSignals(True)
    try:
        setter(value)
    finally:
        widget.blockSignals(False)


class TrackerMeter(QWidget):
    """One round meter of the Play-tab cluster: a raised disc with the tracker's name, a status dot (role colour
    when the tracker sends its CC, faint when it does not) and an outer arc that shows the live level 0..1.

    Click toggles the tracker. Right-click offers "Edit in Assign tab" (`editRequested`). Hovering swaps the
    name for its CC number."""

    clicked = pyqtSignal(str)
    editRequested = pyqtSignal(str)

    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        self.name = name
        self.level = 0.0
        self.enabled = False
        self.cc = DEFAULT_CONFIGS[name].cc
        self.channel = DEFAULT_CONFIGS[name].channel
        self._hover = False
        self._menu: QMenu | None = None
        self._layer: QPixmap | None = None
        self._layer_key: tuple = ()
        self._font_px = 0
        self._font_obj = QFont()
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setMinimumSize(56, 56)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAccessibleName(f"{name} meter")
        self._refresh_tip()

    def sizeHint(self) -> QSize:
        return QSize(78, 78)

    @guarded
    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.clicked.emit(self.name)
            event.accept()
        elif event.key() == Qt.Key.Key_Menu:
            self.show_menu(self.mapToGlobal(self.rect().center()))
            event.accept()
        else:
            super().keyPressEvent(event)

    def role(self) -> str:
        return TRACKER_ROLES[self.name]

    def _refresh_tip(self) -> None:
        state = "ON" if self.enabled else "off"
        what = "the loudness of your voice" if self.name == "env" else f"how close your voice is to '{self.name}'"
        self.setToolTip(f"{self.name} ({state}): {what}.\nSends CC {self.cc} on MIDI channel {self.channel + 1} "
                        f"while on. Click to turn it on or off; right-click to edit it on the Assign tab.")

    def set_level(self, level: float) -> None:
        try:
            level = max(0.0, min(1.0, float(level)))
        except (TypeError, ValueError):
            return
        if level != level:
            return
        if abs(level - self.level) >= ARC_STEP or (level == 0.0 and self.level != 0.0) \
                or (level == 1.0 and self.level != 1.0):
            self.level = level
            self.update()

    def set_enabled(self, on: bool) -> None:
        if bool(on) != self.enabled:
            self.enabled = bool(on)
            self._refresh_tip()
            self.update()

    def set_cc(self, cc: int, channel: int | None = None) -> None:
        channel = self.channel if channel is None else int(channel)
        if (int(cc), channel) != (self.cc, self.channel):
            self.cc, self.channel = int(cc), channel
            self._refresh_tip()
            self.update()

    def enterEvent(self, event) -> None:
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = False
        self.update()
        super().leaveEvent(event)

    @guarded
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.name)
        elif event.button() == Qt.MouseButton.RightButton:
            self.show_menu(event.globalPosition().toPoint())
        event.accept()

    @guarded
    def contextMenuEvent(self, event) -> None:
        event.accept()          # the menu is opened by the right-button press

    def show_menu(self, global_pos=None) -> QMenu:
        """The right-click menu (non-blocking). Its one action asks the window to open the Assign tab here."""
        menu = QMenu(self)
        act = menu.addAction("Edit in Assign tab")
        act.triggered.connect(self._request_edit)
        self._menu = menu
        if global_pos is not None:
            menu.popup(global_pos)
        return menu

    def _request_edit(self, *_) -> None:
        self.editRequested.emit(self.name)

    def _disc_layer(self, d: float) -> QPixmap:
        """The raised disc and the arc track: they only change with the size and the theme."""
        dpr = self.devicePixelRatioF()
        key = (round(d), dpr, theme.version())
        if self._layer is not None and self._layer_key == key:
            return self._layer
        size = int(d) + 12
        pix = QPixmap(int(size * dpr), int(size * dpr))
        pix.setDevicePixelRatio(dpr)
        pix.fill(Qt.GlobalColor.transparent)
        q = QPainter(pix)
        try:
            q.setRenderHint(QPainter.RenderHint.Antialiasing)
            c = QPointF(size / 2.0, size / 2.0)
            ra = d / 2.0 - 1.0
            pen = QPen(qcolor("line"), 3.5)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            q.setPen(pen)
            q.setBrush(Qt.BrushStyle.NoBrush)
            q.drawArc(QRectF(c.x() - ra, c.y() - ra, 2 * ra, 2 * ra), 225 * 16, -270 * 16)
            rb = d / 2.0 - 7.0
            q.setPen(Qt.PenStyle.NoPen)
            q.setBrush(qcolor("shadow"))
            q.drawEllipse(QPointF(c.x(), c.y() + 1.8), rb + 0.6, rb + 0.6)
            grad = QLinearGradient(c.x(), c.y() - rb, c.x(), c.y() + rb)
            raised = qcolor("raised")
            grad.setColorAt(0.0, raised.lighter(112) if theme.current() == "Dark" else raised)
            grad.setColorAt(1.0, raised.darker(108))
            q.setBrush(grad)
            q.drawEllipse(c, rb, rb)
            q.setBrush(Qt.BrushStyle.NoBrush)
            q.setPen(QPen(qcolor("line"), 0.8))
            q.drawEllipse(c, rb, rb)
        finally:
            q.end()
        self._layer, self._layer_key = pix, key
        return pix

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            w, h = float(self.width()), float(self.height())
            d = min(w, h) - 4.0
            if d < 24:
                return
            c = QPointF(w / 2.0, h / 2.0)
            on = self.enabled
            role = qcolor(self.role())
            p.drawPixmap(QPointF(c.x() - (int(d) + 12) / 2.0, c.y() - (int(d) + 12) / 2.0), self._disc_layer(d))
            ra = d / 2.0 - 1.0
            if self.level > 0.002:
                pen = QPen(role, 3.5)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                p.setPen(pen)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setOpacity(1.0 if on else 0.45)
                p.drawArc(QRectF(c.x() - ra, c.y() - ra, 2 * ra, 2 * ra), 225 * 16, int(-270.0 * self.level * 16))
                p.setOpacity(1.0)
            px = max(11, int(d * 0.19))
            if self._font_px != px:
                self._font_px = px
                self._font_obj = QFont(self.font())
                self._font_obj.setPixelSize(px)
                self._font_obj.setWeight(QFont.Weight.DemiBold)
            p.setFont(self._font_obj)
            p.setPen(qcolor("text") if on else qcolor("muted"))
            label = f"CC {self.cc}" if self._hover else self.name
            p.drawText(QRectF(c.x() - d / 2, c.y() - d * 0.27, d, d * 0.3), int(Qt.AlignmentFlag.AlignCenter), label)
            dr = max(2.6, d * 0.045)
            dy = c.y() + d * 0.17
            if on:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(role)
                p.drawEllipse(QPointF(c.x(), dy), dr, dr)
            else:
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(qcolor("faint"), 1.3))
                p.drawEllipse(QPointF(c.x(), dy), dr, dr)
            if self.hasFocus():
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(qcolor("primary_text"), 1.5))
                p.drawEllipse(c, d / 2.0 + 1.5, d / 2.0 + 1.5)
        finally:
            p.end()


class ExpressionCluster(QWidget):
    """The four round meters on a rounded square turned 45 degrees (a diamond) on a recessed surface:
    aaa on top, eee on the left, ooo on the right, env at the bottom, our own small wave glyph in the middle."""

    ORDER = {"aaa": (0, -1), "eee": (-1, 0), "ooo": (1, 0), "env": (0, 1)}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.meters: dict[str, TrackerMeter] = {}
        for name in TRACKERS:
            self.meters[name] = TrackerMeter(name, self)
        opaque_on_panel(self)
        self.setMinimumSize(190, 190)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self._layer: QPixmap | None = None
        self._layer_key: tuple = ()
        self._place()

    def sizeHint(self) -> QSize:
        return QSize(236, 236)

    def _metrics(self) -> tuple[float, float, float, float]:
        """(cx, cy, k, dm): the centre, the distance of the meters from it, the meter size."""
        side = float(min(self.width(), self.height()))
        dm = max(56.0, side * 0.33)
        half_diag = side / 2.0 - 2.0                        # the diamond's tips
        k = half_diag - math.sqrt(2.0) * dm / 2.0 * 0.95
        return self.width() / 2.0, self.height() / 2.0, k, dm

    def _diamond_side(self) -> float:
        side = float(min(self.width(), self.height()))
        return (side / 2.0 - 2.0) * math.sqrt(2.0)

    def _place(self) -> None:
        cx, cy, k, dm = self._metrics()
        for name, (ux, uy) in self.ORDER.items():
            m = self.meters.get(name)
            if m is not None:
                m.setGeometry(int(cx + ux * k - dm / 2.0), int(cy + uy * k - dm / 2.0), int(dm), int(dm))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._place()

    def _static_layer(self) -> QPixmap:
        dpr = self.devicePixelRatioF()
        key = (self.width(), self.height(), dpr, theme.version())
        if self._layer is not None and self._layer_key == key:
            return self._layer
        pix = QPixmap(int(self.width() * dpr), int(self.height() * dpr))
        pix.setDevicePixelRatio(dpr)
        pix.fill(Qt.GlobalColor.transparent)
        q = QPainter(pix)
        try:
            q.setRenderHint(QPainter.RenderHint.Antialiasing)
            cx, cy, k, dm = self._metrics()
            s = self._diamond_side()                            # a square turned 45 degrees around the four meters
            path = QPainterPath()
            rad = s * 0.18
            path.addRoundedRect(QRectF(-s / 2.0, -s / 2.0, s, s), rad, rad)
            q.translate(cx, cy)
            q.rotate(45.0)
            q.setPen(QPen(qcolor("line"), 1.0))
            q.setBrush(qcolor("recess"))
            q.drawPath(path)
            q.resetTransform()
            draw_glyph(q, "wave", cx, cy, max(14.0, k * 0.28), qcolor("faint"), 1.5)
        finally:
            q.end()
        self._layer, self._layer_key = pix, key
        return pix

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            fill_panel(p, event)
            p.drawPixmap(0, 0, self._static_layer())
        finally:
            p.end()


class LiveBar(QWidget):
    """Thin horizontal level bar for an Assign-tab card."""

    def __init__(self, role: str, parent=None):
        super().__init__(parent)
        self.level = 0.0
        self.active = False
        self._role = role
        opaque_on_panel(self)
        self.setFixedHeight(14)
        self.setMinimumWidth(110)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_level(self, level: float) -> None:
        level = max(0.0, min(1.0, float(level)))
        if abs(level - self.level) >= ARC_STEP:
            self.level = level
            self.update()

    def set_active(self, on: bool) -> None:
        if bool(on) != self.active:
            self.active = bool(on)
            self.update()

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            fill_panel(p, event)
            w, h = float(self.width()), float(self.height())
            p.setOpacity(1.0 if self.active else 0.5)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor("recess"))
            p.drawRoundedRect(QRectF(0, 2, w, h - 4), 5, 5)
            fw = (w - 0.0) * self.level
            if fw > 0.5:
                p.setBrush(qcolor(self._role))
                p.drawRoundedRect(QRectF(0, 2, fw, h - 4), 5, 5)
        finally:
            p.end()


class TrackerCard(QFrame):
    """One tracker's settings on the Assign tab."""

    fieldChanged = pyqtSignal(str, str, object)   # tracker, TrackerConfig field, new value
    learnClicked = pyqtSignal(str)
    calibrateClicked = pyqtSignal(str)
    resetClicked = pyqtSignal(str)

    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        self.name = name
        self.is_vowel = name in VOWELS
        role = TRACKER_ROLES[name]
        self.setObjectName("trackerCard")
        self._set_border(False)
        cfg = DEFAULT_CONFIGS[name]

        v = QVBoxLayout(self)
        v.setContentsMargins(16, 12, 16, 12)
        v.setSpacing(10)

        row = QHBoxLayout()
        row.setSpacing(10)
        swatch = QLabel()
        swatch.setFixedSize(12, 12)
        themed(swatch, f"background:@{role}@; border-radius:6px;")
        row.addWidget(swatch)
        self.enabled_check = ToggleSwitch(TRACKER_TITLES[name])
        themed(self.enabled_check, "font-weight:bold;")
        self.enabled_check.setMinimumWidth(190)
        self.enabled_check.setToolTip("Send this tracker as a MIDI CC. Off by default so it never changes "
                                      "your DAW's volume or filter unasked.")
        self.enabled_check.toggled.connect(functools.partial(self._on_field, "enabled", bool))
        row.addWidget(self.enabled_check)
        self.bar = LiveBar(role)
        self.bar.setToolTip("Live level of this tracker (shown even while it is off).")
        row.addWidget(self.bar, 1)
        self.badge = QLabel("calibrated")
        themed(self.badge, f"QLabel {{ background:{OK_WEAK}; border:1px solid {OK}; border-radius:9px;"
                           f" color:{OK}; padding:1px 9px; font-size:12px; }}")
        self.badge.setToolTip("This vowel was calibrated to your voice.")
        self.badge.hide()
        self.calibrate_btn = None
        self.reset_btn = None
        if self.is_vowel:
            row.addWidget(self.badge)
            self.calibrate_btn = QPushButton("Calibrate")
            self.calibrate_btn.setMinimumWidth(104)
            self.calibrate_btn.clicked.connect(lambda _=False: self.calibrateClicked.emit(self.name))
            row.addWidget(self.calibrate_btn)
            self.reset_btn = QPushButton("Reset")
            self.reset_btn.setToolTip("Go back to the average-voice default for this vowel.")
            self.reset_btn.clicked.connect(lambda _=False: self.resetClicked.emit(self.name))
            row.addWidget(self.reset_btn)
        self.learn_btn = QPushButton("Learn")
        self.learn_btn.setMinimumWidth(96)
        self.learn_btn.setToolTip("Sweep this CC 0 -> 127 -> 0 so your DAW's MIDI learn can catch it.")
        self.learn_btn.clicked.connect(lambda _=False: self.learnClicked.emit(self.name))
        row.addWidget(self.learn_btn)
        v.addLayout(row)

        row = QHBoxLayout()
        row.setSpacing(6)

        def cap(text: str, tip: str = "") -> QLabel:
            lab = QLabel(text)
            themed(lab, f"color:{MUTED}; font-size:12px; font-weight:600;")
            if tip:
                lab.setToolTip(tip)
            return lab

        self.cc_spin = _spin(0, 119, cfg.cc, width=76)
        self.cc_spin.setToolTip("MIDI controller (CC) number 0-119. 120-127 are reserved "
                                "channel messages (all notes off etc.).")
        self.cc_spin.valueChanged.connect(functools.partial(self._on_field, "cc", int))
        row.addWidget(cap("CC"))
        row.addWidget(self.cc_spin)
        self.channel_spin = _spin(1, 16, cfg.channel + 1, width=68)
        self.channel_spin.setToolTip("MIDI channel 1-16 for this tracker.")
        self.channel_spin.valueChanged.connect(functools.partial(self._on_field, "channel", lambda x: int(x) - 1))
        row.addWidget(cap("Ch"))
        row.addWidget(self.channel_spin)
        row.addSpacing(8)

        if self.is_vowel:
            self.in_min_spin = _spin(0, 100, round(cfg.in_min * 100), " %", 96)
            self.in_max_spin = _spin(0, 100, round(cfg.in_max * 100), " %", 96)
            conv = lambda x: int(x) / 100.0   # noqa: E731
            in_tip = "Level of the vowel (0-100 %) that maps to the lowest / highest output."
        else:
            self.in_min_spin = _spin(-80, 0, round(cfg.in_min), " dB", 100)
            self.in_max_spin = _spin(-80, 0, round(cfg.in_max), " dB", 100)
            conv = float
            in_tip = "Input level in dBFS that maps to the lowest / highest output."
        self.in_min_spin.setToolTip("Input min. " + in_tip)
        self.in_max_spin.setToolTip("Input max. " + in_tip)
        self.in_min_spin.valueChanged.connect(functools.partial(self._on_field, "in_min", conv))
        self.in_max_spin.valueChanged.connect(functools.partial(self._on_field, "in_max", conv))
        row.addWidget(cap("In", in_tip))
        row.addWidget(self.in_min_spin)
        row.addWidget(cap("-"))
        row.addWidget(self.in_max_spin)
        row.addSpacing(8)

        self.out_min_spin = _spin(0, 127, cfg.out_min, width=76)
        self.out_max_spin = _spin(0, 127, cfg.out_max, width=76)
        out_tip = "CC value sent at the lowest / highest input (0-127)."
        self.out_min_spin.setToolTip("Output min. " + out_tip)
        self.out_max_spin.setToolTip("Output max. " + out_tip)
        self.out_min_spin.valueChanged.connect(functools.partial(self._on_field, "out_min", int))
        self.out_max_spin.valueChanged.connect(functools.partial(self._on_field, "out_max", int))
        row.addWidget(cap("Out", out_tip))
        row.addWidget(self.out_min_spin)
        row.addWidget(cap("-"))
        row.addWidget(self.out_max_spin)
        row.addStretch(1)
        v.addLayout(row)

        row = QHBoxLayout()
        row.setSpacing(6)
        self.smooth_spin = _spin(0, 500, round(cfg.smoothing_ms), " ms", 104)
        self.smooth_spin.setToolTip("Smoothing time: higher = steadier, slower CC.")
        self.smooth_spin.valueChanged.connect(functools.partial(self._on_field, "smoothing_ms", float))
        row.addWidget(cap("Smooth"))
        row.addWidget(self.smooth_spin)
        self.invert_check = ToggleSwitch("Invert")
        self.invert_check.setToolTip("Flip the output: loud / strong input gives a low CC value.")
        self.invert_check.toggled.connect(functools.partial(self._on_field, "invert", bool))
        row.addSpacing(16)
        row.addWidget(self.invert_check)
        row.addStretch(1)
        v.addLayout(row)

    def _set_border(self, highlight: bool) -> None:
        edge = "@primary@" if highlight else LINE
        themed(self, f"QFrame#trackerCard {{ background:transparent; border:1px solid {edge}; border-radius:12px; }}")

    def flash(self) -> None:
        """Show the user which card the Play tab sent them to (the border lights up for a moment)."""
        self._set_border(True)
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(1400, self._unflash)

    def _unflash(self) -> None:
        try:
            self._set_border(False)
        except RuntimeError:
            pass

    @guarded
    def _on_field(self, field: str, conv, value) -> None:
        self.fieldChanged.emit(self.name, field, conv(value))

    def sync_from_config(self, cfg) -> None:
        """Show a TrackerConfig without firing the edit signals."""
        _quiet(self.enabled_check, self.enabled_check.setChecked, bool(cfg.enabled))
        _quiet(self.cc_spin, self.cc_spin.setValue, int(cfg.cc))
        _quiet(self.channel_spin, self.channel_spin.setValue, int(cfg.channel) + 1)
        scale = 100.0 if self.is_vowel else 1.0
        _quiet(self.in_min_spin, self.in_min_spin.setValue, int(round(float(cfg.in_min) * scale)))
        _quiet(self.in_max_spin, self.in_max_spin.setValue, int(round(float(cfg.in_max) * scale)))
        _quiet(self.out_min_spin, self.out_min_spin.setValue, int(cfg.out_min))
        _quiet(self.out_max_spin, self.out_max_spin.setValue, int(cfg.out_max))
        _quiet(self.smooth_spin, self.smooth_spin.setValue, int(round(float(cfg.smoothing_ms))))
        _quiet(self.invert_check, self.invert_check.setChecked, bool(cfg.invert))
        self.bar.set_active(bool(cfg.enabled))

    def set_live(self, level: float, enabled: bool, running: bool, learning: bool, learn_busy: bool,
                 calibrating: str | None, calibrated: bool) -> None:
        self.bar.set_level(level)
        self.bar.set_active(enabled)
        self.learn_btn.setText("Sending..." if learning else "Learn")
        self.learn_btn.setEnabled(not learn_busy)
        if self.is_vowel:
            mine = calibrating == self.name
            self.calibrate_btn.setText("Listening..." if mine else "Calibrate")
            can = bool(running) and calibrating is None
            self.calibrate_btn.setEnabled(can)
            self.calibrate_btn.setToolTip(
                f"Sing '{self.name}' steadily for 2 seconds after pressing." if running
                else "Press Start first")
            self.badge.setVisible(bool(calibrated))
            self.reset_btn.setEnabled(bool(calibrated) and calibrating is None)


class AssignTab(QWidget):
    """The Assign tab: MIDI channels, pitch bend (mirrors of the Play tab) and the four expression trackers."""

    def __init__(self, bend_modes, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(18, 16, 18, 14)
        v.setSpacing(14)

        top = QHBoxLayout()
        top.setSpacing(16)

        box = QGroupBox("MIDI channels")
        f = QFormLayout(box)
        f.setVerticalSpacing(10)
        self.melody_spin = _spin(1, 16, 1, width=90)
        self.melody_spin.setToolTip("MIDI channel for the sung notes (same setting as on the Play tab).")
        f.addRow("Melody", self.melody_spin)
        self.trigger_spin = _spin(1, 16, 10, width=90)
        self.trigger_spin.setToolTip("MIDI channel for triggers. 10 is the General MIDI drum channel "
                                     "(same setting as on the Train tab).")
        f.addRow("Triggers", self.trigger_spin)
        self.chord_spin = _spin(1, 16, 2, width=90)
        self.chord_spin.setToolTip("MIDI channel for the chords (same setting as on the Chords tab).")
        f.addRow("Chords", self.chord_spin)
        top.addWidget(box, 1)

        box = QGroupBox("Pitch bend")
        g = QVBoxLayout(box)
        g.setSpacing(6)
        self.bend_check = ToggleSwitch("Pitch bend on")
        self.bend_check.setChecked(True)
        g.addWidget(self.bend_check)
        row = QHBoxLayout()
        row.addWidget(QLabel("Mode"))
        self.bend_mode_combo = SegmentedSwitch()
        for label, data in bend_modes:
            self.bend_mode_combo.addItem(label, data)
        self.bend_mode_combo.setToolTip("IntelliBend = holds the note steady until you deliberately bend.\n"
                                        "TruBend = follows your voice exactly.")
        row.addWidget(self.bend_mode_combo, 1)
        g.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Range"))
        self.bend_range_spin = _spin(1, 12, 2, " st", 100)
        self.bend_range_spin.setToolTip("Set the same pitch-bend range on your instrument "
                                        "(FL Studio channel settings default: 2 semitones).")
        row.addWidget(self.bend_range_spin)
        row.addStretch(1)
        g.addLayout(row)
        top.addWidget(box, 1)
        v.addLayout(top)

        box = QGroupBox("Expression trackers")
        tv = QVBoxLayout(box)
        tv.setSpacing(8)
        self.help_label = QLabel(HELP_TEXT)
        self.help_label.setWordWrap(True)
        themed(self.help_label, f"color:{MUTED};")
        tv.addWidget(self.help_label)

        status = QHBoxLayout()
        self.calib_label = QLabel(NO_CALIBRATION_TEXT)
        self.calib_label.setWordWrap(True)
        themed(self.calib_label, f"color:{MUTED};")
        status.addWidget(self.calib_label, 1)
        self.formant_label = QLabel("")
        themed(self.formant_label, f"color:{MUTED};")
        self.formant_label.setMinimumWidth(190)
        self.formant_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.formant_label.setToolTip("Live vowel formants (F1 / F2) of your voice - handy for debugging vowels.")
        status.addWidget(self.formant_label)
        tv.addLayout(status)

        self.cards: dict[str, TrackerCard] = {}
        for name in TRACKERS:
            card = TrackerCard(name)
            self.cards[name] = card
            tv.addWidget(card)
        v.addWidget(box)
        v.addStretch(1)
        self._msg = ""

    def set_message(self, message: str, calibrating: str | None) -> None:
        text = message or NO_CALIBRATION_TEXT
        if text != self.calib_label.text():
            self.calib_label.setText(text)
        if calibrating:
            themed(self.calib_label, f"color:{PRIMARY_TEXT}; font-weight:bold;")
        elif message:
            themed(self.calib_label, f"color:{TEXT_HEX};")
        else:
            themed(self.calib_label, f"color:{MUTED};")

    def set_formants(self, formants) -> None:
        if formants:
            text = f"F1 {float(formants[0]):.0f} Hz   F2 {float(formants[1]):.0f} Hz"
        else:
            text = "F1 -   F2 -"
        if text != self.formant_label.text():
            self.formant_label.setText(text)
