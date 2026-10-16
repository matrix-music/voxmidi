"""VoxMIDI "studio console" widgets: knobs, folder tabs, dot toggles, the input LED meter, activity lights,
toggle / segmented switches, the top-bar parts, popovers, toast and a few motion helpers.

Everything is custom-painted (one widget repaints, never a stylesheet per frame) and reads its colours from
`theme.qcolor()` while painting, so a theme or colour-preset change needs no extra work. Each widget keeps the
API of the Qt widget it replaces (QCheckBox, QComboBox, QSlider, QTabWidget), so the windows use them as before.
Animation goes through `motion.MotionValue`: instant with "Reduce motion" on, and instant while the widget is
not on screen. All glyphs (gear, mic, floppy, chevrons ...) are drawn here in code.
"""

from __future__ import annotations

import math
import re

from PyQt6.QtCore import QPointF, QPropertyAnimation, QRectF, QSize, Qt, QTimer, QVariantAnimation, pyqtSignal
from PyQt6.QtGui import (QColor, QFont, QFontMetrics, QLinearGradient, QPainter, QPainterPath, QPalette, QPen,
                         QPixmap, QPolygonF)
from PyQt6.QtWidgets import (QAbstractButton, QAbstractSlider, QFrame, QGraphicsOpacityEffect, QHBoxLayout, QLabel,
                             QLineEdit, QPushButton, QSizePolicy, QSlider, QStackedWidget, QTabBar, QToolButton, QVBoxLayout,
                             QWidget)

from . import motion, theme
from .guard import guarded
from .motion import SOFT, SPRING, Loop, MotionValue
from .theme import qcolor

KNOB_SIZES = {"XS": 26, "S": 34, "M": 46, "L": 62}   # XS: the status-bar volume knob


def _mix(a: QColor, b: QColor, t: float) -> QColor:
    t = max(0.0, min(1.0, t))
    return QColor.fromRgbF(a.redF() + (b.redF() - a.redF()) * t, a.greenF() + (b.greenF() - a.greenF()) * t,
                           a.blueF() + (b.blueF() - a.blueF()) * t, a.alphaF() + (b.alphaF() - a.alphaF()) * t)


def _lerp_rect(a: QRectF, b: QRectF, t: float) -> QRectF:
    return QRectF(a.x() + (b.x() - a.x()) * t, a.y() + (b.y() - a.y()) * t,
                  a.width() + (b.width() - a.width()) * t, a.height() + (b.height() - a.height()) * t)


def _shadow(p: QPainter, rect: QRectF, radius: float, alpha: int = 46) -> None:
    """A soft one-pixel drop shadow under a raised item."""
    p.setPen(Qt.PenStyle.NoPen)
    c = qcolor("shadow")
    c.setAlpha(min(255, int(c.alpha() * alpha / 90.0)))
    p.setBrush(c)
    p.drawRoundedRect(rect.adjusted(-0.5, 0.5, 0.5, 2.0), radius, radius)


def _font(px: int, weight: QFont.Weight = QFont.Weight.DemiBold, base: QFont | None = None) -> QFont:
    f = QFont(base) if base is not None else QFont()
    f.setPixelSize(px)
    f.setWeight(weight)
    return f


def make_scroll_transparent(scroll) -> None:
    """A scroll area over the painted panel: its viewport must not paint its own background."""
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.viewport().setAutoFillBackground(False)
    inner = scroll.widget()
    if inner is not None:
        inner.setAutoFillBackground(False)       # QScrollArea.setWidget turned it on: it would paint the window colour
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)


# ------------------------------------------------------------------------------------------- glyphs

def draw_glyph(p: QPainter, name: str, cx: float, cy: float, size: float, color: QColor, width: float = 1.6) -> None:
    """Our own icon set, drawn with strokes on a 16 x 16 grid and scaled to `size`."""
    p.save()
    try:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.translate(cx - size / 2.0, cy - size / 2.0)
        s = size / 16.0
        p.scale(s, s)
        pen = QPen(color, width)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        if name == "gear":
            teeth = QPen(color, 2.4)
            teeth.setCapStyle(Qt.PenCapStyle.FlatCap)
            p.setPen(teeth)
            for i in range(8):
                a = i * math.pi / 4.0
                p.drawLine(QPointF(8 + 5.6 * math.cos(a), 8 + 5.6 * math.sin(a)),
                           QPointF(8 + 7.6 * math.cos(a), 8 + 7.6 * math.sin(a)))
            p.setPen(pen)
            p.drawEllipse(QPointF(8, 8), 4.6, 4.6)
            p.drawEllipse(QPointF(8, 8), 1.7, 1.7)
        elif name == "home":
            path = QPainterPath()
            path.moveTo(2, 8.2)
            path.lineTo(8, 2.6)
            path.lineTo(14, 8.2)
            path.moveTo(3.9, 7.0)
            path.lineTo(3.9, 13.4)
            path.lineTo(12.1, 13.4)
            path.lineTo(12.1, 7.0)
            p.drawPath(path)
            p.drawLine(QPointF(6.6, 13.4), QPointF(6.6, 9.6))
            p.drawLine(QPointF(9.4, 13.4), QPointF(9.4, 9.6))
            p.drawLine(QPointF(6.6, 9.6), QPointF(9.4, 9.6))
        elif name == "save":
            p.drawRoundedRect(QRectF(2.6, 2.6, 10.8, 10.8), 2.0, 2.0)
            p.drawRect(QRectF(5.2, 2.6, 5.6, 3.4))
            p.drawRect(QRectF(5.0, 8.6, 6.0, 4.8))
        elif name in ("chev_left", "chev_right", "chev_down", "chev_up"):
            pts = {"chev_left": ((10, 3.2), (5.2, 8), (10, 12.8)), "chev_right": ((6, 3.2), (10.8, 8), (6, 12.8)),
                   "chev_down": ((3.2, 6), (8, 10.8), (12.8, 6)), "chev_up": ((3.2, 10), (8, 5.2), (12.8, 10))}[name]
            path = QPainterPath(QPointF(*pts[0]))
            path.lineTo(QPointF(*pts[1]))
            path.lineTo(QPointF(*pts[2]))
            p.drawPath(path)
        elif name == "mic":
            p.drawRoundedRect(QRectF(5.8, 1.6, 4.4, 7.6), 2.2, 2.2)
            p.drawArc(QRectF(3.6, 4.0, 8.8, 8.4), 180 * 16, 180 * 16)
            p.drawLine(QPointF(8, 12.4), QPointF(8, 14.6))
            p.drawLine(QPointF(5.4, 14.6), QPointF(10.6, 14.6))
        elif name == "more":
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(color)
            for x in (3.2, 8.0, 12.8):
                p.drawEllipse(QPointF(x, 8), 1.4, 1.4)
        elif name == "plus":
            p.drawLine(QPointF(8, 3.2), QPointF(8, 12.8))
            p.drawLine(QPointF(3.2, 8), QPointF(12.8, 8))
        elif name == "close":
            p.drawLine(QPointF(4.2, 4.2), QPointF(11.8, 11.8))
            p.drawLine(QPointF(11.8, 4.2), QPointF(4.2, 11.8))
        elif name == "recent":
            p.drawEllipse(QPointF(8, 8), 5.8, 5.8)
            hands = QPainterPath(QPointF(8, 4.6))
            hands.lineTo(QPointF(8, 8))
            hands.lineTo(QPointF(10.4, 9.4))
            p.drawPath(hands)
        elif name == "wave":
            path = QPainterPath(QPointF(1.5, 8))
            path.cubicTo(3.5, 1.0, 5.5, 1.0, 8, 8)
            path.cubicTo(10.5, 15.0, 12.5, 15.0, 14.5, 8)
            p.drawPath(path)
    finally:
        p.restore()


class LogoMark(QWidget):
    """Our own mark: a filled circle with one sine stroke through it (drawn, no asset)."""

    def __init__(self, size: int = 26, parent=None):
        super().__init__(parent)
        self.setFixedSize(size, size)

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            d = float(min(self.width(), self.height()))
            r = QRectF((self.width() - d) / 2.0 + 1, (self.height() - d) / 2.0 + 1, d - 2, d - 2)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor("primary"))
            p.drawEllipse(r)
            pen = QPen(qcolor("on_primary"), max(1.6, d * 0.075))
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            x0, x1, cy, a = r.left() + d * 0.2, r.right() - d * 0.2, r.center().y(), d * 0.21
            w = x1 - x0
            path = QPainterPath(QPointF(x0, cy))
            path.cubicTo(x0 + w * 0.17, cy - a * 1.55, x0 + w * 0.33, cy - a * 1.55, x0 + w * 0.5, cy)
            path.cubicTo(x0 + w * 0.67, cy + a * 1.55, x0 + w * 0.83, cy + a * 1.55, x1, cy)
            p.drawPath(path)
        finally:
            p.end()


# ------------------------------------------------------------------------------------- toggle switch

class ToggleSwitch(QAbstractButton):
    """On/off setting: 44x26 track, 22 px knob that springs across. Same API as QCheckBox
    (isChecked / setChecked / toggled / text), with the label drawn to the right of the switch."""

    TRACK_W, TRACK_H, KNOB, GAP = 44, 26, 22, 10

    def __init__(self, text: str = "", parent=None):
        super().__init__(parent)
        self.setText(text)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self._pos = MotionValue(self, 0.0, lambda _v: self.update())      # knob position (spring, overshoots)
        self._col = MotionValue(self, 0.0, lambda _v: self.update())      # track colour fade
        self._press = MotionValue(self, 0.0, lambda _v: self.update())    # knob stretch while pressed
        self.pressed.connect(lambda: self._press.animate(1.0, 180, SOFT))
        self.released.connect(lambda: self._press.animate(0.0, 180, SOFT))
        self.toggled.connect(lambda _on: self._follow_state())      # a user click (Qt skips checkStateSet there)

    # the animation follows the checked state however it was set (click, setChecked, blocked signals)
    def checkStateSet(self) -> None:
        self._follow_state()

    def _follow_state(self) -> None:
        on = 1.0 if self.isChecked() else 0.0
        self._pos.animate(on, 500, SPRING)
        self._col.animate(on, 200, SOFT)

    def sizeHint(self) -> QSize:
        w = self.TRACK_W
        if self.text():
            w += self.GAP + QFontMetrics(self.font()).horizontalAdvance(self.text()) + 2
        return QSize(w, self.TRACK_H + 4)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            if not self.isEnabled():
                p.setOpacity(0.5)
            y = (self.height() - self.TRACK_H) / 2.0
            track = QRectF(0, y, self.TRACK_W, self.TRACK_H)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(_mix(qcolor("line"), qcolor("primary"), self._col.value))
            p.drawRoundedRect(track, self.TRACK_H / 2.0, self.TRACK_H / 2.0)

            pos, s = self._pos.value, self._press.value
            width = self.KNOB + 6.0 * s
            left = 2.0 + 18.0 * pos - 6.0 * s * max(0.0, min(1.0, pos))
            knob = QRectF(left, y + 2.0, width, self.KNOB)
            _shadow(p, knob, self.KNOB / 2.0, 70)
            p.setBrush(QColor("#ffffff"))
            p.drawRoundedRect(knob, self.KNOB / 2.0, self.KNOB / 2.0)

            if self.hasFocus():
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(qcolor("primary"), 2))
                p.drawRoundedRect(track.adjusted(-2, -2, 2, 2), self.TRACK_H / 2.0 + 2, self.TRACK_H / 2.0 + 2)
            if self.text():
                p.setPen(qcolor("text"))
                p.setFont(self.font())
                p.drawText(QRectF(self.TRACK_W + self.GAP, 0, self.width() - self.TRACK_W - self.GAP, self.height()),
                           int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self.text())
        finally:
            p.end()


# -------------------------------------------------------------------------------------- dot toggle

class DotToggle(QAbstractButton):
    """A role-coloured dot and a title that toggles together (QCheckBox API: isChecked / setChecked / toggled).
    On: the dot is filled in the role colour and the title is bright; off: a hollow dot and a muted title.
    The dot springs when it switches. Used for Triggers, Pitch, Chord, PB and the Built-in light."""

    DOT = 10
    GAP = 8

    def __init__(self, text: str = "", parent=None, role: str = "primary", px: int = 14):
        super().__init__(parent)
        self.setText(text)
        self.setCheckable(True)
        self._role = role
        self._px = px
        self._hover = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self._pos = MotionValue(self, 0.0, lambda _v: self.update())      # fill amount, springs past 1
        self.toggled.connect(lambda _on: self._follow_state())
        self.setFont(_font(px, QFont.Weight.DemiBold, self.font()))

    def setRole(self, role: str) -> None:
        self._role = role
        self.update()

    def role(self) -> str:
        return self._role

    def checkStateSet(self) -> None:
        self._follow_state()

    def _follow_state(self) -> None:
        self._pos.animate(1.0 if self.isChecked() else 0.0, 420, SPRING)

    def sizeHint(self) -> QSize:
        w = self.DOT + 8
        if self.text():
            w += self.GAP - 2 + QFontMetrics(self.font()).horizontalAdvance(self.text()) + 2
        return QSize(w, 26)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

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
            if not self.isEnabled():
                p.setOpacity(0.5)
            role = qcolor(self._role)
            on = self.isChecked()
            cx, cy = 4.0 + self.DOT / 2.0, self.height() / 2.0
            r = self.DOT / 2.0
            ring = role if on or self._hover else qcolor("faint")
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(ring, 1.6))
            p.drawEllipse(QPointF(cx, cy), r - 0.4, r - 0.4)
            k = max(0.0, self._pos.value)
            if k > 0.01:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(role)
                rr = (r - 0.4) * min(1.2, 0.35 + 0.65 * k) + (0.6 if k > 1.0 else 0.0)
                p.drawEllipse(QPointF(cx, cy), rr, rr)
            if self.hasFocus():
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(qcolor("primary_text"), 1.4))
                p.drawRoundedRect(QRectF(0.7, 0.7, self.width() - 1.4, self.height() - 1.4), 6, 6)
            if self.text():
                p.setFont(self.font())
                p.setPen(qcolor("text") if on or self._hover else qcolor("muted"))
                p.drawText(QRectF(4 + self.DOT + self.GAP, 0, self.width() - self.DOT - self.GAP - 4, self.height()),
                           int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self.text())
        finally:
            p.end()


class ChipToggle(QAbstractButton):
    """A small checkable chip (the "Auto" key chip): lit in the role colour while on. QCheckBox API."""

    def __init__(self, text: str = "", parent=None, role: str = "primary"):
        super().__init__(parent)
        self.setText(text)
        self.setCheckable(True)
        self._role = role
        self._hover = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFont(_font(12, QFont.Weight.DemiBold, self.font()))
        self.toggled.connect(lambda _on: self.update())

    def sizeHint(self) -> QSize:
        return QSize(QFontMetrics(self.font()).horizontalAdvance(self.text()) + 18, 26)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def checkStateSet(self) -> None:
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
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            if not self.isEnabled():
                p.setOpacity(0.5)
            on = self.isChecked()
            r = QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
            role = qcolor(self._role)
            if on:
                weak = qcolor(f"{self._role}_weak")
                p.setBrush(weak)
                p.setPen(QPen(role, 1.2))
            else:
                p.setBrush(qcolor("raised") if self._hover else qcolor("recess"))
                p.setPen(QPen(qcolor("line"), 1.0))
            p.drawRoundedRect(r, 8, 8)
            p.setFont(self.font())
            p.setPen(qcolor(f"{self._role}_text") if on else qcolor("muted"))
            p.drawText(r, int(Qt.AlignmentFlag.AlignCenter), self.text())
            if self.hasFocus():
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(qcolor("primary_text"), 1.4))
                p.drawRoundedRect(r.adjusted(-1.5, -1.5, 1.5, 1.5), 9.5, 9.5)
        finally:
            p.end()


# ---------------------------------------------------------------------------------- segmented switch

class SegmentedSwitch(QWidget):
    """2-4 mutually exclusive options in a recessed track; the selected pill slides between them.

    API of the QComboBox it replaces: addItem(text, data) / currentIndex / setCurrentIndex /
    currentIndexChanged / currentData / currentText / findData / itemText / count / blockSignals.
    """

    currentIndexChanged = pyqtSignal(int)
    activated = pyqtSignal(int)          # by the user only

    PAD_X, PAD_Y, TRACK_PAD = 15, 6, 2

    def __init__(self, parent=None, items=()):
        super().__init__(parent)
        self._items: list[tuple[str, object]] = []
        self._off: set[int] = set()          # items that cannot be chosen (setItemEnabled)
        self._index = -1
        self._hover = -1
        self._from: QRectF | None = None
        self._anim = MotionValue(self, 1.0, lambda _v: self.update())
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        f = self.font()
        f.setPixelSize(13)
        f.setWeight(QFont.Weight.DemiBold)
        self.setFont(f)
        for text, data in items:
            self.addItem(text, data)

    # -- combo-like API ----------------------------------------------------------------------

    def count(self) -> int:
        return len(self._items)

    def addItem(self, text: str, data=None) -> None:
        self._items.append((str(text), data))
        self.updateGeometry()
        if len(self._items) == 1:
            self._set_index(0, animate=False)
        self.update()

    def addItems(self, texts) -> None:
        for t in texts:
            self.addItem(t)

    def clear(self) -> None:
        self._items.clear()
        self._off.clear()
        self._index = -1
        self.updateGeometry()
        self.update()

    def setItemEnabled(self, i: int, on: bool) -> None:
        """An item that is off is drawn dim and cannot be chosen by mouse or keys (the current one stays)."""
        if not 0 <= i < len(self._items):
            return
        if on:
            self._off.discard(i)
        else:
            self._off.add(i)
        self.update()

    def isItemEnabled(self, i: int) -> bool:
        return 0 <= i < len(self._items) and i not in self._off

    def itemText(self, i: int) -> str:
        return self._items[i][0] if 0 <= i < len(self._items) else ""

    def itemData(self, i: int, role=None):
        return self._items[i][1] if 0 <= i < len(self._items) else None

    def currentIndex(self) -> int:
        return self._index

    def currentText(self) -> str:
        return self.itemText(self._index)

    def currentData(self, role=None):
        return self.itemData(self._index)

    def findData(self, data, role=None, flags=None) -> int:
        for i, (_t, d) in enumerate(self._items):
            if d == data:
                return i
        return -1

    def findText(self, text: str, flags=None) -> int:
        for i, (t, _d) in enumerate(self._items):
            if t == text:
                return i
        return -1

    def setCurrentIndex(self, i: int) -> None:
        i = int(i)
        if 0 <= i < len(self._items):
            self._set_index(i, animate=True)

    def setCurrentText(self, text: str) -> None:
        self.setCurrentIndex(self.findText(text))

    def _set_index(self, i: int, animate: bool) -> None:
        if i == self._index:
            return
        old = self._index
        if animate and old >= 0 and not motion.reduced() and self.isVisible():
            self._from = self._thumb_rect()
            self._index = i
            self._anim.animate(1.0, 500, SPRING, start=0.0)
        else:
            self._index = i
            self._anim.set(1.0)
        self.update()
        self.currentIndexChanged.emit(i)

    # -- geometry ---------------------------------------------------------------------------

    def _text_widths(self) -> list[int]:
        fm = QFontMetrics(self.font())
        return [fm.horizontalAdvance(t) + 2 * self.PAD_X for t, _ in self._items]

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(self.font())
        return QSize(sum(self._text_widths()) + 2 * self.TRACK_PAD, fm.height() + 2 * self.PAD_Y + 2 * self.TRACK_PAD)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def _rects(self) -> list[QRectF]:
        n = len(self._items)
        if not n:
            return []
        widths = self._text_widths()
        inner = self.width() - 2 * self.TRACK_PAD
        extra = max(0.0, inner - sum(widths)) / n
        x, out = float(self.TRACK_PAD), []
        for w in widths:
            out.append(QRectF(x, self.TRACK_PAD, w + extra, self.height() - 2 * self.TRACK_PAD))
            x += w + extra
        return out

    def _thumb_rect(self) -> QRectF:
        rects = self._rects()
        if not (0 <= self._index < len(rects)):
            return QRectF()
        dest = rects[self._index]
        if self._anim.value >= 1.0 and not self._anim.running or self._from is None:
            return dest
        return _lerp_rect(self._from, dest, self._anim.value)

    def _index_at(self, x: float) -> int:
        for i, r in enumerate(self._rects()):
            if r.left() <= x <= r.right():
                return i
        return -1

    # -- input -------------------------------------------------------------------------------

    @guarded
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            i = self._index_at(event.position().x())
            if i >= 0 and i not in self._off:
                changed = i != self._index
                self._set_index(i, animate=True)
                if changed:
                    self.activated.emit(i)
        event.accept()

    @guarded
    def mouseMoveEvent(self, event) -> None:
        i = self._index_at(event.position().x())
        if i != self._hover:
            self._hover = i
            self.update()

    def leaveEvent(self, event) -> None:
        self._hover = -1
        self.update()

    @guarded
    def keyPressEvent(self, event) -> None:
        k = event.key()
        if k in (Qt.Key.Key_Left, Qt.Key.Key_Up):
            self._step_to(-1)
        elif k in (Qt.Key.Key_Right, Qt.Key.Key_Down):
            self._step_to(1)
        else:
            super().keyPressEvent(event)

    def _step_to(self, d: int) -> None:
        """The next enabled item in direction d (none: stay)."""
        i = self._index + d
        while 0 <= i < len(self._items):
            if i not in self._off:
                self.setCurrentIndex(i)
                return
            i += d

    # -- painting ----------------------------------------------------------------------------

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            if not self.isEnabled():
                p.setOpacity(0.5)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor("recess"))
            p.drawRoundedRect(QRectF(self.rect()), 8, 8)
            if self._index >= 0:
                thumb = self._thumb_rect()
                _shadow(p, thumb, 6, 40)
                p.setBrush(qcolor("raised"))
                p.drawRoundedRect(thumb, 6, 6)
            p.setFont(self.font())
            for i, r in enumerate(self._rects()):
                on = i == self._index
                if i in self._off:
                    p.setPen(qcolor("faint"))
                else:
                    p.setPen(qcolor("text") if on or i == self._hover else qcolor("muted"))
                p.drawText(r, int(Qt.AlignmentFlag.AlignCenter), self._items[i][0])
            if self.hasFocus():
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(qcolor("primary_text"), 1.5))
                p.drawRoundedRect(QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75), 8, 8)
        finally:
            p.end()


# ------------------------------------------------------------------------------------------ tabs

class SegmentedTabBar(QTabBar):
    """Tabs as a segmented control: recessed track, raised selected pill that slides."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDrawBase(False)
        self.setExpanding(False)
        self.setUsesScrollButtons(False)
        self.setElideMode(Qt.TextElideMode.ElideNone)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self._from: QRectF | None = None
        self._shown = -1
        self._hover = -1
        self._anim = MotionValue(self, 1.0, lambda _v: self.update())
        self.currentChanged.connect(self._on_current)
        f = self.font()
        f.setPixelSize(14)
        f.setWeight(QFont.Weight.DemiBold)
        self.setFont(f)

    def tabSizeHint(self, index: int) -> QSize:
        fm = QFontMetrics(self.font())
        return QSize(fm.horizontalAdvance(self.tabText(index)) + 40, fm.height() + 16)

    def minimumTabSizeHint(self, index: int) -> QSize:
        return self.tabSizeHint(index)

    def _pill(self, i: int) -> QRectF:
        return QRectF(self.tabRect(i)).adjusted(2, 2, -2, -2)

    def _on_current(self, i: int) -> None:
        if i < 0:
            return
        if self._shown >= 0 and not motion.reduced() and self.isVisible():
            self._from = self._thumb()
            self._shown = i
            self._anim.animate(1.0, 500, SPRING, start=0.0)
        else:
            self._shown = i
            self._anim.set(1.0)
        self.update()

    def _thumb(self) -> QRectF:
        i = self.currentIndex()
        if i < 0:
            return QRectF()
        dest = self._pill(i)
        if self._from is None or (self._anim.value >= 1.0 and not self._anim.running):
            return dest
        return _lerp_rect(self._from, dest, self._anim.value)

    @guarded
    def mouseMoveEvent(self, event) -> None:
        h = self.tabAt(event.position().toPoint())
        if h != self._hover:
            self._hover = h
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = -1
        self.update()
        super().leaveEvent(event)

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor("recess"))
            p.drawRoundedRect(QRectF(self.rect()), 8, 8)
            cur = self.currentIndex()
            if cur >= 0:
                thumb = self._thumb()
                _shadow(p, thumb, 6, 40)
                p.setBrush(qcolor("raised"))
                p.drawRoundedRect(thumb, 6, 6)
            p.setFont(self.font())
            for i in range(self.count()):
                p.setPen(qcolor("text") if i == cur or i == self._hover else qcolor("muted"))
                p.drawText(QRectF(self.tabRect(i)), int(Qt.AlignmentFlag.AlignCenter), self.tabText(i))
        finally:
            p.end()


class SegmentedTabWidget(QWidget):
    """QTabWidget's API (addTab / tabText / widget / currentIndex / currentWidget / currentChanged ...) with a
    compact, left-aligned tab bar above a stack of pages."""

    currentChanged = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        self._bar = self._make_bar()
        row.addWidget(self._bar)
        row.addStretch(1)
        self._bar_row = row
        v.addLayout(row)
        self._stack = QStackedWidget()
        v.addWidget(self._stack, 1)
        self._bar.currentChanged.connect(self._on_bar)

    def _make_bar(self) -> QTabBar:
        return SegmentedTabBar(self)

    def tabBar(self) -> QTabBar:
        return self._bar

    def addTab(self, widget: QWidget, label: str) -> int:
        self._stack.addWidget(widget)
        return self._bar.addTab(label)

    def count(self) -> int:
        return self._bar.count()

    def tabText(self, i: int) -> str:
        return self._bar.tabText(i)

    def setTabText(self, i: int, text: str) -> None:
        self._bar.setTabText(i, text)

    def widget(self, i: int):
        return self._stack.widget(i)

    def indexOf(self, w: QWidget) -> int:
        return self._stack.indexOf(w)

    def currentIndex(self) -> int:
        return self._bar.currentIndex()

    def currentWidget(self):
        return self._stack.currentWidget()

    def setCurrentIndex(self, i: int) -> None:
        self._bar.setCurrentIndex(i)

    def setCurrentWidget(self, w: QWidget) -> None:
        i = self._stack.indexOf(w)
        if i >= 0:
            self._bar.setCurrentIndex(i)

    def _on_bar(self, i: int) -> None:
        if 0 <= i < self._stack.count():
            self._stack.setCurrentIndex(i)
        self.currentChanged.emit(i)


class FolderTabBar(QTabBar):
    """Folder tabs on the window colour. The active tab is panel-coloured with rounded top corners and flows
    into the panel below it through two small concave corners. Inactive tabs are muted text that lightens on hover."""

    HEIGHT = 40
    FILLET = 9.0
    GAP = 6

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDrawBase(False)
        self.setExpanding(False)
        self.setUsesScrollButtons(False)
        self.setElideMode(Qt.TextElideMode.ElideNone)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._hover = -1
        self.setFont(_font(14, QFont.Weight.DemiBold, self.font()))

    def tabSizeHint(self, index: int) -> QSize:
        fm = QFontMetrics(self.font())
        return QSize(fm.horizontalAdvance(self.tabText(index)) + 36 + self.GAP, self.HEIGHT)

    def minimumTabSizeHint(self, index: int) -> QSize:
        return self.tabSizeHint(index)

    def sizeHint(self) -> QSize:
        s = super().sizeHint()
        return QSize(s.width(), self.HEIGHT)

    def minimumSizeHint(self) -> QSize:
        s = super().minimumSizeHint()
        return QSize(s.width(), self.HEIGHT)

    def tab_rect_visual(self, i: int) -> QRectF:
        """The painted tab (the tab rect without the gap between tabs)."""
        g = self.GAP / 2.0
        return QRectF(self.tabRect(i)).adjusted(g if i > 0 else 0.0, 4, -g, 0)

    def tab_path(self, i: int) -> QPainterPath:
        r = self.tab_rect_visual(i)
        f, rad = self.FILLET, 12.0
        x0, x1, y0, yb = r.left(), r.right(), r.top(), float(self.height())
        path = QPainterPath()
        if x0 > 0.5:
            path.moveTo(x0 - f, yb)
            path.quadTo(x0, yb, x0, yb - f)
        else:
            path.moveTo(x0, yb)
        path.lineTo(x0, y0 + rad)
        path.arcTo(QRectF(x0, y0, 2 * rad, 2 * rad), 180, -90)
        path.lineTo(x1 - rad, y0)
        path.arcTo(QRectF(x1 - 2 * rad, y0, 2 * rad, 2 * rad), 90, -90)
        path.lineTo(x1, yb - f)
        path.quadTo(x1, yb, x1 + f, yb)
        path.lineTo(x0 - f if x0 > 0.5 else x0, yb)
        path.closeSubpath()
        return path

    @guarded
    def mouseMoveEvent(self, event) -> None:
        h = self.tabAt(event.position().toPoint())
        if h != self._hover:
            self._hover = h
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = -1
        self.update()
        super().leaveEvent(event)

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            cur = self.currentIndex()
            if cur >= 0:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(qcolor("panel"))
                p.drawPath(self.tab_path(cur))
            p.setFont(self.font())
            for i in range(self.count()):
                r = self.tab_rect_visual(i)
                if i != cur and i == self._hover:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(qcolor("recess"))
                    p.drawRoundedRect(r.adjusted(0, 2, 0, -4), 9, 9)
                p.setPen(qcolor("text") if i == cur or i == self._hover else qcolor("muted"))
                p.drawText(r.adjusted(0, 0, 0, -2), int(Qt.AlignmentFlag.AlignCenter), self.tabText(i))
            if self.hasFocus() and cur >= 0:
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(qcolor("primary_text"), 1.4))
                p.drawRoundedRect(self.tab_rect_visual(cur).adjusted(2, 2, -2, -4), 9, 9)
        finally:
            p.end()


class FolderTabWidget(SegmentedTabWidget):
    """The QTabWidget-compatible folder tabs: a tab bar on the window colour above a rounded panel that holds
    the pages. The panel is painted here, so the pages stay transparent."""

    RADIUS = 16.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.layout().setSpacing(0)
        self._bar_row.setContentsMargins(0, 0, 0, 0)
        self._stack.setContentsMargins(0, 0, 0, 0)
        self._bar.currentChanged.connect(lambda _i: self.update())

    def _make_bar(self) -> QTabBar:
        return FolderTabBar(self)

    def panel_top(self) -> int:
        return self._stack.geometry().top()

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            top = float(self.panel_top())
            w, h, r = float(self.width()), float(self.height()), self.RADIUS
            cur = self.currentIndex()
            square_tl = cur >= 0 and self._bar.tab_rect_visual(cur).left() <= 0.5
            path = QPainterPath()
            path.moveTo(0, top if square_tl else top + r)
            if not square_tl:
                path.arcTo(QRectF(0, top, 2 * r, 2 * r), 180, -90)
            path.lineTo(w - r, top)
            path.arcTo(QRectF(w - 2 * r, top, 2 * r, 2 * r), 90, -90)
            path.lineTo(w, h - r)
            path.arcTo(QRectF(w - 2 * r, h - 2 * r, 2 * r, 2 * r), 0, -90)
            path.lineTo(r, h)
            path.arcTo(QRectF(0, h - 2 * r, 2 * r, 2 * r), 270, -90)
            path.closeSubpath()
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor("panel"))
            p.drawPath(path)
        finally:
            p.end()


# ------------------------------------------------------------------------------------ value bubble

class KnobEditor(QLineEdit):
    """A small text field over a knob: type a number (units optional), Enter applies, Esc cancels,
    clicking elsewhere applies. Text without a number is refused and stays open, selected."""

    def __init__(self, knob: "Knob"):
        host = knob.window()
        super().__init__(host)
        self._knob = knob
        self._done = False
        self.setObjectName("knobEditor")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setAccessibleName(f"Type a value for {knob.label() or knob.accessibleName() or 'the knob'}")
        m = re.search(r"[-+]?\d+(?:[.,]\d+)?", knob.valueText())
        self.setText(m.group(0) if m else str(knob.value()))
        w = max(72, QFontMetrics(self.font()).horizontalAdvance("-000.0 dB") + 16)
        h = 28
        c = knob.mapTo(host, knob.disc_rect().center().toPoint())
        x = max(4, min(host.width() - w - 4, c.x() - w // 2))
        y = max(4, min(host.height() - h - 4, c.y() - h // 2))
        self.setGeometry(x, y, w, h)
        self.returnPressed.connect(self._on_return)
        self.show()
        self.raise_()
        self.selectAll()
        self.setFocus(Qt.FocusReason.PopupFocusReason)

    @guarded
    def _on_return(self) -> None:
        self.close_editor(commit=True)

    def close_editor(self, commit: bool) -> None:
        if self._done:
            return
        if commit and not self._knob.commitText(self.text()):
            self.setProperty("invalid", True)
            self.style().unpolish(self)
            self.style().polish(self)
            self.selectAll()
            return
        self._done = True
        self._knob._editor_closed(self)
        self.hide()
        self._knob.setFocus(Qt.FocusReason.OtherFocusReason)
        self.deleteLater()

    @guarded
    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close_editor(commit=False)
            event.accept()
            return
        super().keyPressEvent(event)

    @guarded
    def focusOutEvent(self, event) -> None:
        super().focusOutEvent(event)
        if not self._done:
            self._knob.commitText(self.text())  # clicking elsewhere applies a valid number, drops the rest
            self._done = True
            self._knob._editor_closed(self)
            self.hide()
            self.deleteLater()


class ValueBubble(QWidget):
    """The little value read-out above a knob or the gate tick while it is hovered or dragged. A child of the
    window (so it can overhang the knob), transparent to the mouse."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self._text = ""
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFont(_font(12, QFont.Weight.DemiBold, self.font()))
        self.hide()

    def pop(self, anchor: QWidget, rect: QRectF, text: str, side: str = "above") -> None:
        """Show `text` next to `rect` (in `anchor` coordinates). `side`: above | right | left."""
        win = self.parentWidget()
        if win is None or not text:
            self.hide()
            return
        self._text = text
        fm = QFontMetrics(self.font())
        w, h = fm.horizontalAdvance(text) + 18, fm.height() + 8
        top_left = anchor.mapTo(win, rect.topLeft().toPoint())
        cx, cy = top_left.x() + rect.width() / 2.0, top_left.y() + rect.height() / 2.0
        if side == "right":
            x, y = top_left.x() + rect.width() + 8, cy - h / 2.0
        elif side == "left":
            x, y = top_left.x() - w - 8, cy - h / 2.0
        else:
            x, y = cx - w / 2.0, top_left.y() - h - 6
            if y < 2:
                y = top_left.y() + rect.height() + 6
        x = max(2.0, min(float(win.width() - w - 2), x))
        y = max(2.0, min(float(win.height() - h - 2), y))
        self.setGeometry(int(x), int(y), int(w), int(h))
        self.raise_()
        self.show()
        self.update()

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
            p.setPen(QPen(qcolor("line"), 1.0))
            p.setBrush(qcolor("raised"))
            p.drawRoundedRect(r, 7, 7)
            p.setFont(self.font())
            p.setPen(qcolor("text"))
            p.drawText(r, int(Qt.AlignmentFlag.AlignCenter), self._text)
        finally:
            p.end()


def bubble_for(owner: QWidget) -> ValueBubble | None:
    """The owner's value bubble (made on first use as a child of its window), or None when it has no window."""
    win = owner.window()
    if win is None or win is owner:
        return None
    b = getattr(owner, "_bubble", None)
    try:
        if b is not None and b.parentWidget() is win:
            return b
    except RuntimeError:
        pass
    b = ValueBubble(win)
    owner._bubble = b
    owner.destroyed.connect(b.deleteLater)
    return b


# --------------------------------------------------------------------------------------------- knob

class Knob(QAbstractSlider):
    """A round control with a 270 degree arc. QSlider-compatible: value / setValue / setRange / minimum /
    maximum / setSingleStep / setPageStep, valueChanged(int), sliderPressed / sliderReleased, blockSignals.

    Drag up or right to increase (a full range takes ~220 px; Shift = fine x0.1). Double-click or Ctrl+click
    resets to the default. The wheel steps by one (Shift: fine). With focus: arrows +-1 step, PgUp / PgDn
    +-10, Home / End = min / max. Programmatic setValue animates the arc; a user drag never lags.

    Extras: setDefault, setFormatter(fn(int) -> str), setRole("primary" | "secondary" | "tertiary" | "warm"),
    setBipolar(bool), setLabel, valueText(). Sizes S 34 px, M 46 px, L 62 px; M and L show the value in the centre,
    S shows it in a bubble while hovered or dragged.
    """

    DRAG_PX = 220.0          # drag distance for the whole range ...
    PX_PER_STEP = 3.0        # ... but at least this many pixels per step, so a slow drag never skips a value
    MAX_DRAG_PX = 800.0      # (wide ranges like 20-400 BPM: Shift, the wheel or typing give single steps)
    LABEL_H = 16

    def __init__(self, label: str = "", size: str = "M", parent=None, role: str = "primary"):
        super().__init__(parent)
        self.setOrientation(Qt.Orientation.Vertical)
        self._size = size if size in KNOB_SIZES else "M"
        self._d = KNOB_SIZES[self._size]
        self._label = str(label)
        self._role = role
        self._bipolar = False
        self._default: int | None = None
        self._fmt = None
        self._parse = None
        self._editor: KnobEditor | None = None
        self._drag = False
        self._press_pos = QPointF()
        self._last_pos = QPointF()
        self._acc = 0.0
        self._wheel_acc = 0.0
        self._hover = False
        self._user = False
        self._layer: QPixmap | None = None
        self._layer_key: tuple = ()
        self._bubble: ValueBubble | None = None
        self.setRange(0, 100)
        self.setSingleStep(1)
        self.setPageStep(10)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self._shown = MotionValue(self, self._frac(), lambda _v: self.update())
        self.setAccessibleName(self._label)
        self._sync_accessible()

    # -- configuration ---------------------------------------------------------------------------

    def setLabel(self, text: str) -> None:
        self._label = str(text)
        self.setAccessibleName(self._label)
        self.updateGeometry()
        self.update()

    def label(self) -> str:
        return self._label

    def setRole(self, role: str) -> None:
        if role != self._role:
            self._role = role
            self.update()

    def role(self) -> str:
        return self._role

    def setBipolar(self, on: bool) -> None:
        self._bipolar = bool(on)
        self.update()

    def isBipolar(self) -> bool:
        return self._bipolar

    def setDefault(self, value: int) -> None:
        self._default = int(value)

    def default(self) -> int:
        if self._default is not None:
            return max(self.minimum(), min(self.maximum(), self._default))
        if self._bipolar:
            return int(round((self.minimum() + self.maximum()) / 2.0))
        return self.minimum()

    def setFormatter(self, fn) -> None:
        self._fmt = fn
        self._sync_accessible()
        self.update()

    def valueText(self) -> str:
        v = self.value()
        if self._fmt is not None:
            try:
                return str(self._fmt(v))
            except Exception:
                pass
        return str(v)

    def knob_size(self) -> str:
        return self._size

    def _sync_accessible(self) -> None:
        self.setAccessibleDescription(self.valueText())

    # -- geometry --------------------------------------------------------------------------------

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(_font(12, QFont.Weight.DemiBold, self.font()))
        w = max(self._d + (4 if self._size == "XS" else 10), fm.horizontalAdvance(self._label) + 6 if self._label else 0)
        h = int(self._d + 2 * self._pad()) + (self.LABEL_H if self._label else 0)
        return QSize(w, h)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def _pad(self) -> float:
        return 1.0 if self._size == "XS" else 4.0

    def disc_rect(self) -> QRectF:
        """The knob itself (arc included), in widget coordinates."""
        return QRectF((self.width() - self._d) / 2.0, self._pad(), float(self._d), float(self._d))

    def _frac(self) -> float:
        span = self.maximum() - self.minimum()
        return 0.0 if span <= 0 else (self.value() - self.minimum()) / span

    # -- value plumbing --------------------------------------------------------------------------

    def sliderChange(self, change) -> None:
        super().sliderChange(change)
        try:
            if change == QAbstractSlider.SliderChange.SliderValueChange or \
                    change == QAbstractSlider.SliderChange.SliderRangeChange:
                self._sync_accessible()
                if self._user or change == QAbstractSlider.SliderChange.SliderRangeChange:
                    self._shown.set(self._frac())
                else:
                    self._shown.animate(self._frac(), 260, SOFT)
                if self._bubble is not None and self._bubble.isVisible():
                    self._pop_bubble()
        except Exception:
            pass

    def _set_user(self, value: int) -> None:
        value = max(self.minimum(), min(self.maximum(), int(value)))
        if value != self.value():
            self._user = True
            try:
                self.setValue(value)
            finally:
                self._user = False

    def reset(self) -> None:
        """Back to the default value (double-click / Ctrl+click)."""
        self._set_user(self.default())

    def _span(self) -> int:
        return max(1, self.maximum() - self.minimum())

    def _drag_px(self) -> float:
        return min(self.MAX_DRAG_PX, max(self.DRAG_PX, self._span() * self.PX_PER_STEP))

    # -- typing a value (right-click, Enter or F2) -----------------------------------------------

    def setValueParser(self, fn) -> None:
        """fn(number typed, in the units the knob shows) -> raw value. Default: the number itself."""
        self._parse = fn

    def parseText(self, text: str) -> int | None:
        """The raw value for typed text like "-42", "-42 dB", "75%", "1,5" (None if there is no number)."""
        m = re.search(r"[-+]?\d+(?:[.,]\d+)?", str(text))
        if m is None:
            return None
        num = float(m.group(0).replace(",", "."))
        try:
            raw = self._parse(num) if self._parse is not None else num
            raw = float(raw)
        except (TypeError, ValueError, ArithmeticError):
            return None
        if not math.isfinite(raw):
            return None
        return max(self.minimum(), min(self.maximum(), int(round(raw))))

    def editValue(self) -> "KnobEditor | None":
        """Open the small text field over the knob to type an exact value."""
        if not self.isEnabled():
            return None
        if self._editor is not None:
            self._editor.close_editor(commit=False)
        self._hide_bubble()
        self._editor = KnobEditor(self)
        return self._editor

    def _editor_closed(self, editor) -> None:
        if self._editor is editor:
            self._editor = None

    def commitText(self, text: str) -> bool:
        """Apply typed text as if the user had dragged there. False when it holds no number."""
        raw = self.parseText(text)
        if raw is None:
            return False
        self.sliderPressed.emit()           # listeners that save on release see a complete gesture
        self._set_user(raw)
        self.sliderReleased.emit()
        return True

    @guarded
    def contextMenuEvent(self, event) -> None:
        self.editValue()
        event.accept()

    # -- bubble ----------------------------------------------------------------------------------

    def _pop_bubble(self) -> None:
        b = bubble_for(self)
        if b is not None:
            b.pop(self, self.disc_rect(), self.valueText(), "above")

    def _hide_bubble(self) -> None:
        if self._bubble is not None:
            try:
                self._bubble.hide()
            except RuntimeError:
                self._bubble = None

    def enterEvent(self, event) -> None:
        self._hover = True
        if self._size in ("S", "XS") and self.isEnabled():
            self._pop_bubble()
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = False
        if not self._drag:
            self._hide_bubble()
        self.update()
        super().leaveEvent(event)

    def hideEvent(self, event) -> None:
        self._hide_bubble()
        super().hideEvent(event)

    # -- input -----------------------------------------------------------------------------------

    @guarded
    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self.isEnabled():
            event.ignore()
            return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.reset()
            event.accept()
            return
        self._drag = True
        self._press_pos = self._last_pos = event.position()
        self._acc = float(self.value())
        self.setCursor(Qt.CursorShape.SizeVerCursor)
        self.setSliderDown(True)
        self._pop_bubble()
        self.update()
        event.accept()

    @guarded
    def mouseMoveEvent(self, event) -> None:
        if not self._drag:
            event.ignore()
            return
        pos = event.position()
        d_up = self._last_pos.y() - pos.y()
        d_right = pos.x() - self._last_pos.x()
        self._last_pos = pos
        fine = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        step = (d_up + d_right) / self._drag_px() * self._span() * (0.1 if fine else 1.0)
        self._acc = max(float(self.minimum()), min(float(self.maximum()), self._acc + step))
        self._set_user(int(round(self._acc)))
        event.accept()

    @guarded
    def mouseReleaseEvent(self, event) -> None:
        if self._drag:
            self._drag = False
            self.unsetCursor()
            self.setSliderDown(False)
            if not self._hover:
                self._hide_bubble()
            elif self._size not in ("S", "XS"):
                self._hide_bubble()
            self.update()
            event.accept()
        else:
            event.ignore()

    @guarded
    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self.reset()
            event.accept()

    @guarded
    def wheelEvent(self, event) -> None:
        if not self.isEnabled():
            event.ignore()
            return
        dy = event.angleDelta().y()
        if dy == 0:
            event.ignore()
            return
        fine = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if int(round(self._wheel_acc)) != self.value():
            self._wheel_acc = float(self.value())
        self._wheel_acc += (dy / 120.0) * self.singleStep() * (0.1 if fine else 1.0)
        self._wheel_acc = max(float(self.minimum()), min(float(self.maximum()), self._wheel_acc))
        self._set_user(int(round(self._wheel_acc)))
        if self._size in ("S", "XS"):
            self._pop_bubble()
        event.accept()

    @guarded
    def keyPressEvent(self, event) -> None:
        k = event.key()
        v = self.value()
        if k in (Qt.Key.Key_Right, Qt.Key.Key_Up):
            self._set_user(v + self.singleStep())
        elif k in (Qt.Key.Key_Left, Qt.Key.Key_Down):
            self._set_user(v - self.singleStep())
        elif k == Qt.Key.Key_PageUp:
            self._set_user(v + self.pageStep())
        elif k == Qt.Key.Key_PageDown:
            self._set_user(v - self.pageStep())
        elif k == Qt.Key.Key_Home:
            self._set_user(self.minimum())
        elif k == Qt.Key.Key_End:
            self._set_user(self.maximum())
        elif k in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_F2):
            self.editValue()
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    def focusInEvent(self, event) -> None:
        self.update()
        super().focusInEvent(event)

    def focusOutEvent(self, event) -> None:
        self.update()
        super().focusOutEvent(event)

    # -- painting --------------------------------------------------------------------------------

    def _disc_layer(self) -> QPixmap:
        """Track arc, shadow and body (everything that does not depend on the value), drawn once."""
        dpr = self.devicePixelRatioF()
        key = (self._d, dpr, theme.version())
        if self._layer is not None and self._layer_key == key:
            return self._layer
        d = self._d
        size = d + 8
        pix = QPixmap(int(size * dpr), int(size * dpr))
        pix.setDevicePixelRatio(dpr)
        pix.fill(Qt.GlobalColor.transparent)
        q = QPainter(pix)
        try:
            q.setRenderHint(QPainter.RenderHint.Antialiasing)
            c = QPointF(size / 2.0, size / 2.0)
            ra = d / 2.0 - 2.0
            pen = QPen(qcolor("line"), 3.0)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            q.setPen(pen)
            q.setBrush(Qt.BrushStyle.NoBrush)
            q.drawArc(QRectF(c.x() - ra, c.y() - ra, 2 * ra, 2 * ra), 225 * 16, -270 * 16)
            rb = d / 2.0 - 6.0
            q.setPen(Qt.PenStyle.NoPen)
            q.setBrush(qcolor("shadow"))
            q.drawEllipse(QPointF(c.x(), c.y() + 1.6), rb + 0.5, rb + 0.5)
            grad = QLinearGradient(c.x(), c.y() - rb, c.x(), c.y() + rb)
            raised = qcolor("raised")
            grad.setColorAt(0.0, raised.lighter(112) if theme.current() == "Dark" else raised)
            grad.setColorAt(1.0, raised.darker(108))
            q.setBrush(grad)
            q.drawEllipse(c, rb, rb)
            q.setBrush(Qt.BrushStyle.NoBrush)
            hl = qcolor("highlight")
            q.setPen(QPen(hl, 1.0))
            q.drawArc(QRectF(c.x() - rb + 0.5, c.y() - rb + 0.5, 2 * rb - 1, 2 * rb - 1), 30 * 16, 120 * 16)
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
            if not self.isEnabled():
                p.setOpacity(0.5)
            disc = self.disc_rect()
            d = self._d
            p.drawPixmap(QPointF(disc.left() - 4.0, disc.top() - 4.0), self._disc_layer())
            c = disc.center()
            ra = d / 2.0 - 2.0
            frac = max(0.0, min(1.0, self._shown.value))
            role = qcolor(self._role)
            pen = QPen(role, 3.0)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            arc = QRectF(c.x() - ra, c.y() - ra, 2 * ra, 2 * ra)
            if self._bipolar:
                sweep = -(frac - 0.5) * 270.0
                if abs(sweep) > 0.3:
                    p.drawArc(arc, 90 * 16, int(sweep * 16))
            elif frac > 0.002:
                p.drawArc(arc, 225 * 16, int(-270.0 * frac * 16))
            rb = d / 2.0 - 6.0
            ang = math.radians(225.0 - 270.0 * frac)
            pr = rb - 3.6
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(role)
            p.drawEllipse(QPointF(c.x() + pr * math.cos(ang), c.y() - pr * math.sin(ang)),
                          1.9 if d <= 34 else 2.3, 1.9 if d <= 34 else 2.3)
            if self._size not in ("S", "XS"):
                text = self.valueText()
                px = 11 if self._size == "M" else 14
                f = _font(px, QFont.Weight.DemiBold, self.font())
                fm = QFontMetrics(f)
                avail = 2 * rb - 8
                while fm.horizontalAdvance(text) > avail and px > 8:
                    px -= 1
                    f.setPixelSize(px)
                    fm = QFontMetrics(f)
                p.setFont(f)
                p.setPen(qcolor("text"))
                p.drawText(QRectF(c.x() - rb, c.y() - rb + 3.0, 2 * rb, 2 * rb), int(Qt.AlignmentFlag.AlignCenter),
                           text)
            if self.hasFocus() and self.focusPolicy() != Qt.FocusPolicy.NoFocus:
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(qcolor("primary_text"), 1.5))
                p.drawEllipse(c, d / 2.0 + 1.5, d / 2.0 + 1.5)
            if self._label:
                p.setFont(_font(12, QFont.Weight.DemiBold, self.font()))
                p.setPen(qcolor("text") if self._hover or self._drag else qcolor("muted"))
                p.drawText(QRectF(0, disc.bottom() + 2.0, self.width(), self.LABEL_H),
                           int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop), self._label)
        finally:
            p.end()


# ------------------------------------------------------------------------------------ input LED meter

class InputMeter(QWidget):
    """A thin vertical column of LED dots showing the input level, with a horizontal tick at the gate level.
    Dragging the tick (or clicking in the column) sets the gate: `gateChanged(float dB)` fires while it moves.
    Open gate: the lit dots are in colour; closed gate: they are dimmed."""

    gateChanged = pyqtSignal(float)

    MIN_DB, MAX_DB = -80.0, 0.0
    DOT, PITCH = 5.0, 8.0

    def __init__(self, parent=None, gate_min: float = -80.0, gate_max: float = -20.0):
        super().__init__(parent)
        self._level = self.MIN_DB
        self._gate = -50.0
        self._open = False
        self._gate_min, self._gate_max = float(gate_min), float(gate_max)
        self._lit = 0
        self._drag = False
        self._hover = False
        self._layer: QPixmap | None = None
        self._layer_key: tuple = ()
        self._bubble: ValueBubble | None = None
        self.setFixedWidth(18)
        self.setMinimumHeight(120)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.SizeVerCursor)
        self.setMouseTracking(True)
        self.setToolTip("Input level. Drag the tick (or click) to set the noise gate.")

    # -- geometry --------------------------------------------------------------------------------

    def _top(self) -> float:
        return 6.0

    def _bottom(self) -> float:
        return self.height() - 6.0

    def _count(self) -> int:
        return max(4, int((self._bottom() - self._top()) // self.PITCH))

    def _y_for_db(self, db: float) -> float:
        t = (max(self.MIN_DB, min(self.MAX_DB, db)) - self.MIN_DB) / (self.MAX_DB - self.MIN_DB)
        return self._bottom() - t * (self._bottom() - self._top())

    def _db_for_y(self, y: float) -> float:
        span = max(1.0, self._bottom() - self._top())
        t = (self._bottom() - y) / span
        return self.MIN_DB + max(0.0, min(1.0, t)) * (self.MAX_DB - self.MIN_DB)

    def gate(self) -> float:
        return self._gate

    def level(self) -> float:
        return self._level

    # -- state in --------------------------------------------------------------------------------

    def set_gate(self, gate_db: float) -> None:
        g = float(gate_db)
        if abs(g - self._gate) > 1e-6:
            self._gate = g
            self.setToolTip(f"Input level. Gate {g:.0f} dB: drag the tick (or click) to set it.")
            self.update()

    def set_level(self, level_db: float, gate_open: bool) -> None:
        try:
            lvl = float(level_db)
        except (TypeError, ValueError):
            return
        if lvl != lvl:
            lvl = self.MIN_DB
        lvl = max(self.MIN_DB, min(self.MAX_DB, lvl))
        n = self._count()
        lit = int(round((lvl - self.MIN_DB) / (self.MAX_DB - self.MIN_DB) * n))
        gate_open = bool(gate_open)
        self._level = lvl
        if lit != self._lit or gate_open != self._open:
            self._lit, self._open = lit, gate_open
            self.update()

    # -- input -----------------------------------------------------------------------------------

    def _set_gate_from_y(self, y: float) -> None:
        db = max(self._gate_min, min(self._gate_max, round(self._db_for_y(y))))
        if abs(db - self._gate) > 1e-6:
            self.set_gate(db)
            self.gateChanged.emit(float(db))
        self._pop_bubble()

    def _pop_bubble(self) -> None:
        b = bubble_for(self)
        if b is not None:
            y = self._y_for_db(self._gate)
            b.pop(self, QRectF(0, y - 2, self.width(), 4), f"Gate {self._gate:.0f} dB", "right")

    def _hide_bubble(self) -> None:
        if self._bubble is not None:
            try:
                self._bubble.hide()
            except RuntimeError:
                self._bubble = None

    @guarded
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self._drag = True
            self._set_gate_from_y(event.position().y())
            event.accept()
        else:
            event.ignore()

    @guarded
    def mouseMoveEvent(self, event) -> None:
        if self._drag:
            self._set_gate_from_y(event.position().y())
            event.accept()

    @guarded
    def mouseReleaseEvent(self, event) -> None:
        if self._drag:
            self._drag = False
            self._hide_bubble()
            event.accept()

    def enterEvent(self, event) -> None:
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = False
        self.update()
        super().leaveEvent(event)

    # -- painting --------------------------------------------------------------------------------

    def _dot_colour(self, i: int, n: int, cols) -> QColor:
        db = self.MIN_DB + (i + 0.5) / n * (self.MAX_DB - self.MIN_DB)
        if db > -6.0:
            return cols[2]
        if db > -18.0:
            return cols[1]
        return cols[0]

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
            q.setPen(Qt.PenStyle.NoPen)
            q.setBrush(qcolor("recess"))
            n = self._count()
            cx = 6.0
            for i in range(n):
                y = self._bottom() - (i + 0.5) * (self._bottom() - self._top()) / n
                q.drawEllipse(QPointF(cx, y), self.DOT / 2.0, self.DOT / 2.0)
        finally:
            q.end()
        self._layer, self._layer_key = pix, key
        return pix

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.drawPixmap(0, 0, self._static_layer())
            n = self._count()
            cx = 6.0
            p.setPen(Qt.PenStyle.NoPen)
            p.setOpacity(1.0 if self._open else 0.38)
            step = (self._bottom() - self._top()) / n
            cols = (qcolor("primary"), qcolor("warm"), qcolor("bad"))
            last = None
            rad = self.DOT / 2.0 + 0.4
            for i in range(min(self._lit, n)):
                col = self._dot_colour(i, n, cols)
                if col is not last:
                    p.setBrush(col)
                    last = col
                p.drawEllipse(QPointF(cx, self._bottom() - (i + 0.5) * step), rad, rad)
            p.setOpacity(1.0)
            gy = self._y_for_db(self._gate)
            col = qcolor("text") if (self._hover or self._drag) else qcolor("muted")
            pen = QPen(col, 2.0)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawLine(QPointF(0.5, gy), QPointF(11.5, gy))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            p.drawPolygon(QPolygonF([QPointF(17.0, gy - 3.5), QPointF(12.0, gy), QPointF(17.0, gy + 3.5)]))
        finally:
            p.end()


# ---------------------------------------------------------------------------------- activity light

class ActivityLight(QWidget):
    """A status-bar light with a caption ("MIDI out"): faint when off, lit when on, with a brief flash on activity."""

    def __init__(self, text: str, parent=None, role: str = "secondary"):
        super().__init__(parent)
        self._text = text
        self._role = role
        self._on = False
        self._flash = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(110)
        self._timer.timeout.connect(self._flash_off)
        self.setFont(_font(12, QFont.Weight.DemiBold, self.font()))
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def text(self) -> str:
        return self._text

    def isOn(self) -> bool:
        return self._on

    def isFlashing(self) -> bool:
        return self._flash

    def set_on(self, on: bool) -> None:
        on = bool(on)
        if on != self._on:
            self._on = on
            if not on:
                self._flash = False
                self._timer.stop()
            self.update()

    def flash(self) -> None:
        """One brief blink (MIDI just left the app)."""
        if not self._on:
            return
        was = self._flash
        self._flash = True
        self._timer.start()
        if not was:
            self.update()

    def _flash_off(self) -> None:
        if self._flash:
            self._flash = False
            self.update()

    def sizeHint(self) -> QSize:
        return QSize(QFontMetrics(self.font()).horizontalAdvance(self._text) + 22, 22)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            cy = self.height() / 2.0
            role = qcolor(self._role)
            if self._on:
                if self._flash:
                    halo = qcolor(f"{self._role}_mid")
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(halo)
                    p.drawEllipse(QPointF(6.5, cy), 6.5, 6.5)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(role)
                p.drawEllipse(QPointF(6.5, cy), 3.6 if not self._flash else 4.2, 3.6 if not self._flash else 4.2)
            else:
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(qcolor("faint"), 1.3))
                p.drawEllipse(QPointF(6.5, cy), 3.3, 3.3)
            p.setFont(self.font())
            p.setPen(qcolor("text") if self._on else qcolor("faint"))
            p.drawText(QRectF(17, 0, self.width() - 17, self.height()),
                       int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self._text)
        finally:
            p.end()


class StatusToggle(DotToggle):
    """The status bar's "Built-in" light: a DotToggle at 12 px in the secondary-tinted style."""

    def __init__(self, text: str = "", parent=None, role: str = "secondary"):
        super().__init__(text, parent, role=role, px=12)

    def sizeHint(self) -> QSize:
        s = super().sizeHint()
        return QSize(s.width() + 4, 22)


# -------------------------------------------------------------------------------------------- slider

class SpringSlider(QSlider):
    """The pre-v2 slider (4 px track, 20 px knob that grows while pressed). The windows use `Knob` now; this stays
    for code that wants a plain horizontal slider, restyled to the v2 tokens."""

    KNOB = 20

    def __init__(self, orientation=Qt.Orientation.Horizontal, parent=None):
        super().__init__(orientation, parent)
        self._knob = MotionValue(self, 1.0, lambda _v: self.update())
        self._drag = False
        self.setMinimumHeight(26)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        return QSize(120, 26)

    def _frac(self) -> float:
        span = self.maximum() - self.minimum()
        return 0.0 if span <= 0 else (self.value() - self.minimum()) / span

    def _set_from_x(self, x: float) -> None:
        r = self.KNOB / 2.0
        usable = max(1.0, self.width() - 2 * r)
        frac = max(0.0, min(1.0, (x - r) / usable))
        self.setValue(self.minimum() + int(round(frac * (self.maximum() - self.minimum()))))

    @guarded
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self._drag = True
            self.setSliderDown(True)
            self._knob.animate(1.35, 350, SPRING)
            self._set_from_x(event.position().x())
            event.accept()
        else:
            super().mousePressEvent(event)

    @guarded
    def mouseMoveEvent(self, event) -> None:
        if self._drag:
            self._set_from_x(event.position().x())
            event.accept()
        else:
            super().mouseMoveEvent(event)

    @guarded
    def mouseReleaseEvent(self, event) -> None:
        if self._drag:
            self._drag = False
            self.setSliderDown(False)
            self._knob.animate(1.0, 350, SPRING)
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            if not self.isEnabled():
                p.setOpacity(0.5)
            r = self.KNOB / 2.0
            w, cy = float(self.width()), self.height() / 2.0
            cx = r + (w - 2 * r) * self._frac()
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor("line"))
            p.drawRoundedRect(QRectF(0, cy - 2, w, 4), 2, 2)
            p.setBrush(qcolor("primary"))
            p.drawRoundedRect(QRectF(0, cy - 2, max(0.0, cx), 4), 2, 2)
            rad = r * self._knob.value
            p.setBrush(qcolor("shadow"))
            p.drawEllipse(QPointF(cx, cy + 1.2), rad + 0.5, rad + 0.5)
            p.setBrush(QColor("#ffffff"))
            p.drawEllipse(QPointF(cx, cy), rad, rad)
            if self.hasFocus() and self.focusPolicy() != Qt.FocusPolicy.NoFocus:
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(qcolor("primary_text"), 2))
                p.drawEllipse(QPointF(cx, cy), rad + 3, rad + 3)
        finally:
            p.end()


class ReadoutLabel(QLabel):
    """A value readout (600, centred) that bumps (scale 1.3 at 40 %) when `bump()` is called."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self._scale = 1.0
        self._bump = QVariantAnimation(self)
        self._bump.setDuration(450)
        self._bump.setStartValue(1.0)
        self._bump.setKeyValueAt(0.4, 1.3)
        self._bump.setEndValue(1.0)
        self._bump.setEasingCurve(SOFT)
        self._bump.valueChanged.connect(self._on_bump)
        f = self.font()
        f.setWeight(QFont.Weight.DemiBold)
        self.setFont(f)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumWidth(58)

    def _on_bump(self, v) -> None:
        self._scale = float(v)
        self.update()

    def bump(self) -> None:
        if motion.reduced() or not self.isVisible():
            return
        self._bump.stop()
        self._bump.start()

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            p.setFont(self.font())
            p.setPen(self.palette().color(QPalette.ColorRole.WindowText))
            if self._scale != 1.0:
                c = QPointF(self.width() / 2.0, self.height() / 2.0)
                p.translate(c)
                p.scale(self._scale, self._scale)
                p.translate(-c)
            p.drawText(QRectF(self.rect()), int(self.alignment()), self.text())
        finally:
            p.end()


class StepButton(QPushButton):
    """A round 28 px minus / plus button for a plain slider."""

    def __init__(self, text: str, parent=None):
        super().__init__(text, parent)
        self.setProperty("kind", "chip")
        self.setFixedSize(28, 28)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAutoRepeat(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)


def slider_row(slider: QSlider, label: ReadoutLabel, step: int = 1, steps: bool = True) -> QHBoxLayout:
    """[-] slider [+] readout, for a plain slider. The step buttons move the slider by `step`."""
    row = QHBoxLayout()
    row.setSpacing(8)
    row.setContentsMargins(0, 0, 0, 0)
    if steps:
        minus = StepButton("−")
        minus.setToolTip("One step down")
        minus.clicked.connect(lambda _=False: _step(slider, label, -step))
        row.addWidget(minus)
    row.addWidget(slider, 1)
    if steps:
        plus = StepButton("+")
        plus.setToolTip("One step up")
        plus.clicked.connect(lambda _=False: _step(slider, label, step))
        row.addWidget(plus)
        slider.setProperty("step_buttons", (minus, plus))
    row.addWidget(label)
    return row


def _step(slider: QSlider, label: ReadoutLabel, delta: int) -> None:
    before = slider.value()
    slider.setValue(before + delta)
    if slider.value() != before:
        label.bump()


# --------------------------------------------------------------------------- top bar and its parts

class StatusDot(QWidget):
    """The little status dot: faint while idle, primary while running (with a gentle beat)."""

    def __init__(self, size: int = 8, parent=None):
        super().__init__(parent)
        self._d = size
        self._live = False
        self._scale = 1.0
        self.setFixedSize(size + 8, size + 8)
        self._loop = Loop(self, 1100, self._on_phase)

    def _on_phase(self, ph: float) -> None:
        scale = 1.0 + 0.6 * math.sin(math.pi * ph / 0.6) if ph < 0.6 else 1.0
        if abs(scale - self._scale) < 0.004:
            return                          # the dot rests for the second half of every beat: nothing to redraw
        self._scale = scale
        self.update()

    def set_live(self, on: bool) -> None:
        on = bool(on)
        if on != self._live:
            self._live = on
            self.update()
        self._loop.set_active(on and self.isVisible())

    @property
    def live(self) -> bool:
        return self._live

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._loop.set_active(self._live)

    def hideEvent(self, event) -> None:
        self._loop.set_active(False)
        super().hideEvent(event)

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor("ok") if self._live else qcolor("faint"))
            r = self._d / 2.0 * (self._scale if self._live else 1.0)
            p.drawEllipse(QPointF(self.width() / 2.0, self.height() / 2.0), r, r)
        finally:
            p.end()


class RunButton(QPushButton):
    """The Start / Stop pill: primary while stopped, raised while running.
    Lifts on hover and squeezes to 0.9 on press, then springs back."""

    def __init__(self, text: str = "Start", parent=None):
        super().__init__(text, parent)
        self._running = False
        self._col = MotionValue(self, 0.0, lambda _v: self.update())
        self._press = MotionValue(self, 1.0, lambda _v: self.update())
        self._lift = MotionValue(self, 0.0, lambda _v: self.update())
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.pressed.connect(lambda: self._press.animate(0.92, 70, SOFT))
        self.released.connect(lambda: self._press.animate(1.0, 380, SPRING))
        f = self.font()
        f.setWeight(QFont.Weight.DemiBold)
        self.setFont(f)

    def set_running(self, on: bool) -> None:
        on = bool(on)
        if on != self._running:
            self._running = on
            self._col.animate(1.0 if on else 0.0, 200, SOFT)

    @property
    def running(self) -> bool:
        return self._running

    def sizeHint(self) -> QSize:
        w = max(88, QFontMetrics(self.font()).horizontalAdvance(self.text()) + 44)
        return QSize(w, 38)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def enterEvent(self, event) -> None:
        self._lift.animate(1.0, 380, SPRING)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._lift.animate(0.0, 380, SPRING)
        super().leaveEvent(event)

    def pill_rect(self) -> QRectF:
        """The button face at rest (the bar draws its pulse ring around this)."""
        return QRectF(0, 3, self.width(), self.height() - 6)

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            if not self.isEnabled():
                p.setOpacity(0.5)
            rect = self.pill_rect().translated(0, -1.5 * self._lift.value)
            c = rect.center()
            p.translate(c)
            p.scale(self._press.value, self._press.value)
            p.translate(-c)
            face = _mix(qcolor("primary"), qcolor("raised"), self._col.value)
            if self.underMouse() and self.isEnabled():
                face = face.lighter(108)
            p.setPen(QPen(_mix(qcolor("primary"), qcolor("line"), self._col.value), 1.0))
            p.setBrush(face)
            p.drawRoundedRect(rect, rect.height() / 2.0, rect.height() / 2.0)
            p.setFont(self.font())
            p.setPen(_mix(qcolor("on_primary"), qcolor("text"), self._col.value))
            p.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), self.text())
        finally:
            p.end()


class TopBar(QFrame):
    """The window-coloured bar. While `set_live(True)` a soft primary ring pulses out of the Start button."""

    RING = 12.0

    def __init__(self, run_button: RunButton, parent=None):
        super().__init__(parent)
        self._run = run_button
        self._live = False
        self._q = 0.0
        self._loop = Loop(self, 2200, self._on_phase)

    def set_live(self, on: bool) -> None:
        self._live = bool(on)
        self._loop.set_active(self._live and self.isVisible())

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._loop.set_active(self._live)

    def hideEvent(self, event) -> None:
        self._loop.set_active(False)
        super().hideEvent(event)

    def _ring_rect(self) -> QRectF:
        g = self._run.geometry()
        return QRectF(g.x(), g.y() + 3, g.width(), g.height() - 6)

    def _on_phase(self, ph: float) -> None:
        q = SOFT.valueForProgress(min(1.0, ph / 0.7))
        if q >= 1.0 and self._q >= 1.0:
            return                          # the ring has faded out and waits for the next pulse
        self._q = q
        m = int(self.RING) + 3
        self.update(self._ring_rect().adjusted(-m, -m, m, m).toAlignedRect())

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.fillRect(self.rect(), qcolor("window"))
            if self._live and self._q < 1.0 and not motion.reduced():
                spread = self.RING * self._q
                col = qcolor("primary_weak")
                col.setAlphaF(col.alphaF() * (1.0 - self._q))
                r = self._ring_rect().adjusted(-spread, -spread, spread, spread)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(col)
                p.drawRoundedRect(r, r.height() / 2.0, r.height() / 2.0)
        finally:
            p.end()


class GlyphButton(QToolButton):
    """A flat button that draws one of our own glyphs. QToolButton API (so it can carry a menu)."""

    def __init__(self, glyph: str, tip: str = "", parent=None, size: int = 30, glyph_px: int = 16):
        super().__init__(parent)
        self._glyph = glyph
        self._glyph_px = glyph_px
        self._active = False
        self._hover = False
        self.setToolTip(tip)
        self.setProperty("kind", "icon")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(size, size)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)

    def glyph(self) -> str:
        return self._glyph

    def set_glyph(self, name: str) -> None:
        if name != self._glyph:
            self._glyph = name
            self.update()

    def set_active(self, on: bool) -> None:
        """Highlighted (a primary-filled square): the save button while there are unsaved changes."""
        if bool(on) != self._active:
            self._active = bool(on)
            self.update()

    def is_active(self) -> bool:
        return self._active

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
            if not self.isEnabled():
                p.setOpacity(0.45)
            r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
            if self._active:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(qcolor("primary"))
                p.drawRoundedRect(r, 8, 8)
                col = qcolor("on_primary")
            else:
                if self._hover or self.isDown():
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(qcolor("raised") if self.isDown() is False else qcolor("recess"))
                    p.drawRoundedRect(r, 8, 8)
                col = qcolor("text") if self._hover else qcolor("muted")
            draw_glyph(p, self._glyph, self.width() / 2.0, self.height() / 2.0, float(self._glyph_px), col)
            if self.hasFocus():
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(qcolor("primary_text"), 1.4))
                p.drawRoundedRect(r.adjusted(-0.5, -0.5, 0.5, 0.5), 8.5, 8.5)
        finally:
            p.end()


def icon_button(glyph: str, tip: str) -> GlyphButton:
    """A 30 px glyph button ("gear", "home", "save", "more" ...)."""
    return GlyphButton(glyph, tip)


class ProfileNameButton(QToolButton):
    """The profile name in the browser bar. `text()` keeps the full "Profile: name" (for tests and accessibility);
    what is drawn is just the name, elided to fit. Clicking opens the profile menu."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._display = ""
        self._hover = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(30)
        self.setMinimumWidth(120)
        self.setMaximumWidth(220)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFont(_font(14, QFont.Weight.DemiBold, self.font()))

    def set_display(self, name: str) -> None:
        if name != self._display:
            self._display = name
            self.update()

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(self.font())
        text = self._display or "No profile"
        return QSize(min(220, max(120, fm.horizontalAdvance(text) + 28)), 30)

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
            r = QRectF(self.rect())
            if self._hover or self.isDown():
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(qcolor("raised"))
                p.drawRoundedRect(r.adjusted(1, 1, -1, -1), 8, 8)
            p.setFont(self.font())
            fm = QFontMetrics(self.font())
            text = self._display or "No profile"
            p.setPen(qcolor("text") if self._display else qcolor("faint"))
            p.drawText(r.adjusted(10, 0, -10, 0), int(Qt.AlignmentFlag.AlignCenter),
                       fm.elidedText(text, Qt.TextElideMode.ElideRight, int(r.width()) - 20))
            if self.hasFocus():
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(qcolor("primary_text"), 1.4))
                p.drawRoundedRect(r.adjusted(1, 1, -1, -1), 8, 8)
        finally:
            p.end()


class DeviceChip(QAbstractButton):
    """The input-device chip of the top bar: a mic glyph, the short device name and a chevron. Click opens the
    device popover."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._open = False
        self._hover = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(32)
        self.setMaximumWidth(210)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFont(_font(13, QFont.Weight.DemiBold, self.font()))

    def set_open(self, on: bool) -> None:
        if bool(on) != self._open:
            self._open = bool(on)
            self.update()

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(self.font())
        return QSize(min(210, fm.horizontalAdvance(self.text() or "No input") + 66), 32)

    def minimumSizeHint(self) -> QSize:
        return QSize(96, 32)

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
            r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
            p.setPen(QPen(qcolor("primary") if self._open else qcolor("line"), 1.0))
            p.setBrush(qcolor("raised") if (self._hover or self._open) else qcolor("recess"))
            p.drawRoundedRect(r, 8, 8)
            draw_glyph(p, "mic", 19, r.center().y(), 16, qcolor("muted"))
            p.setFont(self.font())
            fm = QFontMetrics(self.font())
            p.setPen(qcolor("text"))
            p.drawText(QRectF(34, 0, r.width() - 34 - 24, r.height()),
                       int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                       fm.elidedText(self.text() or "No input", Qt.TextElideMode.ElideRight, int(r.width()) - 60))
            draw_glyph(p, "chev_down", r.right() - 14, r.center().y(), 11, qcolor("muted"), 1.8)
            if self.hasFocus():
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(qcolor("primary_text"), 1.4))
                p.drawRoundedRect(r.adjusted(-1, -1, 1, 1), 9, 9)
        finally:
            p.end()


# ---------------------------------------------------------------------------------------- popover

class Popover(QFrame):
    """A small floating panel (device options, bend options ...). A frameless popup: it closes when the user
    clicks anywhere else. Put widgets in `self.body` (a QVBoxLayout)."""

    closed = pyqtSignal()
    MARGIN = 10

    def __init__(self, parent: QWidget):
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(self.MARGIN + 14, self.MARGIN + 12, self.MARGIN + 14, self.MARGIN + 14)
        outer.setSpacing(0)
        self.body = QVBoxLayout()
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(10)
        outer.addLayout(self.body)

    def show_below(self, anchor: QWidget, align: str = "right", side: str = "below") -> None:
        """Open next to `anchor` (side "below" or "above"; it flips when there is no room), its right (or left) edges
        aligned, and kept on the screen."""
        self.adjustSize()
        hint = self.sizeHint()
        w, h = hint.width(), hint.height()
        top = anchor.mapToGlobal(anchor.rect().topLeft())
        bottom = anchor.mapToGlobal(anchor.rect().bottomLeft())
        x = bottom.x() + anchor.width() - w + self.MARGIN if align == "right" else bottom.x() - self.MARGIN
        y_below = bottom.y() + 2 - self.MARGIN + 4
        y_above = top.y() - 2 - h + self.MARGIN - 4
        scr = anchor.screen().availableGeometry() if anchor.screen() is not None else None
        y = y_below if side == "below" else y_above
        if scr is not None:
            if side == "below" and y_below + h > scr.bottom() and y_above >= scr.top():
                y = y_above
            elif side == "above" and y_above < scr.top() and y_below + h <= scr.bottom():
                y = y_below
            x = max(scr.left(), min(x, scr.right() - w))
            y = max(scr.top(), min(y, scr.bottom() - h))
        self.move(int(x), int(y))
        self.show()

    def showEvent(self, event) -> None:
        super().showEvent(event)

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self.closed.emit()

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            m = float(self.MARGIN)
            r = QRectF(self.rect()).adjusted(m, m, -m, -m)
            sh = QColor(0, 0, 0)
            for i in range(6):
                sh.setAlpha(int((14 if theme.current() == "Dark" else 7) * (6 - i) / 6.0 + 2))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(sh)
                p.drawRoundedRect(r.adjusted(-i, -i + 2, i, i + 2), 14 + i, 14 + i)
            p.setPen(QPen(qcolor("line"), 1.0))
            p.setBrush(qcolor("raised"))
            p.drawRoundedRect(r, 14, 14)
        finally:
            p.end()


# ------------------------------------------------------------------------------------- toast / alert

class Toast(QWidget):
    """A snackbar at the bottom centre of its parent: text-coloured pill with window-coloured text,
    pops up with the spring, fades out."""

    SLACK = 26

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self._text = ""
        self._dismissing = False
        self._p = MotionValue(self, 0.0, lambda _v: self._on_p())
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.dismiss)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.hide()

    def text(self) -> str:
        return self._text

    def _font(self):
        f = self.font()
        f.setPixelSize(14)
        return f

    def show_message(self, text: str, ms: int = 3500) -> None:
        text = str(text).strip()
        if not text:
            return
        self._text = text
        fm = QFontMetrics(self._font())
        w = min(max(160, fm.horizontalAdvance(text) + 36), max(200, self.parentWidget().width() - 40))
        self.resize(w + 16, 40 + self.SLACK)
        self._place()
        self.raise_()
        self._dismissing = False
        was_hidden = not self.isVisible()
        if was_hidden:
            self._p.set(0.0)
        self.show()
        self._p.animate(1.0, 550, SPRING)
        self._timer.start(ms)
        self.update()

    def _place(self) -> None:
        par = self.parentWidget()
        if par is not None:
            self.move((par.width() - self.width()) // 2, par.height() - self.height() - 30)

    def dismiss(self) -> None:
        if not self.isVisible():
            return
        self._dismissing = True
        self._p.animate(0.0, 200, SOFT)
        if not self._p.running:
            self.hide()

    def _on_p(self) -> None:
        if self._dismissing and self._p.value <= 0.001:
            self.hide()
        else:
            self.update()

    @guarded
    def paintEvent(self, event) -> None:
        if not self._text:
            return
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            v = self._p.value
            p.setOpacity(max(0.0, min(1.0, v)))
            body = QRectF(8, self.SLACK / 2.0, self.width() - 16, self.height() - self.SLACK)
            c = body.center()
            p.translate(c.x(), c.y() + 18.0 * (1.0 - v))
            s = 0.9 + 0.1 * v
            p.scale(s, s)
            p.translate(-c)
            _shadow(p, body, 10, 60)
            p.setBrush(qcolor("text"))
            p.drawRoundedRect(body, 10, 10)
            p.setFont(self._font())
            p.setPen(qcolor("window"))
            fm = QFontMetrics(self._font())
            p.drawText(body, int(Qt.AlignmentFlag.AlignCenter),
                       fm.elidedText(self._text, Qt.TextElideMode.ElideRight, int(body.width()) - 24))
        finally:
            p.end()


def shake(widget: QWidget) -> None:
    """Shake a widget sideways once (an alert that just appeared). No-op with Reduce motion."""
    try:
        if motion.reduced() or not widget.isVisible():
            return
    except RuntimeError:  # deleted meanwhile
        return
    old = getattr(widget, "_shake_anim", None)
    if old is not None:
        old.stop()
        widget.move(widget._shake_base)
    base = widget.pos()
    widget._shake_base = base
    anim = QPropertyAnimation(widget, b"pos", widget)
    anim.setDuration(420)
    anim.setStartValue(base)
    for t, dx in ((0.15, -7), (0.35, 6), (0.55, -4), (0.75, 3), (0.9, -1)):
        anim.setKeyValueAt(t, base + type(base)(dx, 0))
    anim.setEndValue(base)
    anim.setEasingCurve(SOFT)
    widget._shake_anim = anim
    anim.start()


class AlertLabel(QLabel):
    """A warn-coloured message box (radius 12) that shakes once each time it appears."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        from .theme import TEXT, WARN_BG, WARN_LINE, themed
        themed(self, f"QLabel {{ background:{WARN_BG}; border:1px solid {WARN_LINE}; border-radius:12px;"
                     f" color:{TEXT}; padding:10px 14px; }}")
        self.setWordWrap(True)
        self.setTextFormat(Qt.TextFormat.RichText)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # a bound method, not a lambda: PyQt drops it if the label is deleted before the timer fires
        # (a lambda would raise "wrapped C/C++ object has been deleted" inside Qt -> process abort)
        QTimer.singleShot(0, self._shake_once)

    def _shake_once(self) -> None:
        shake(self)


# ------------------------------------------------------------------------------- collapsible group

class _Arrow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(14, 14)
        self._rot = MotionValue(self, 90.0, lambda _v: self.update())

    def set_open(self, on: bool) -> None:
        self._rot.animate(90.0 if on else 0.0, 400, SPRING)

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.translate(self.width() / 2.0, self.height() / 2.0)
            p.rotate(self._rot.value)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor("muted"))
            p.drawPolygon(QPolygonF([QPointF(-2.5, -4), QPointF(3.5, 0), QPointF(-2.5, 4)]))
        finally:
            p.end()


class CollapsibleBox(QFrame):
    """A settings group: a header with a triangle that rotates 90 degrees (spring) and a body.
    Build the body with `box.body` (e.g. `QFormLayout(box.body)`). Open by default."""

    toggled = pyqtSignal(bool)

    def __init__(self, title: str, parent=None, open_: bool = True):
        super().__init__(parent)
        self.setObjectName("collapsibleBox")
        self._open = bool(open_)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        head = QPushButton()
        head.setProperty("kind", "ghost")
        head.setCursor(Qt.CursorShape.PointingHandCursor)
        head.setFlat(True)
        hl = QHBoxLayout(head)
        hl.setContentsMargins(4, 2, 4, 2)
        hl.setSpacing(10)
        self.arrow = _Arrow()
        self.arrow._rot.set(90.0 if self._open else 0.0)
        hl.addWidget(self.arrow)
        self.title_label = QLabel(title)
        from .theme import themed
        themed(self.title_label, "font-size:15px; font-weight:600;")
        self.title_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        hl.addWidget(self.title_label)
        hl.addStretch(1)
        head.clicked.connect(lambda _=False: self.set_open(not self._open))
        self.header = head
        outer.addWidget(head)
        self.body = QWidget()
        self.body.setVisible(self._open)
        outer.addWidget(self.body)

    def is_open(self) -> bool:
        return self._open

    def set_open(self, on: bool) -> None:
        on = bool(on)
        if on == self._open:
            return
        self._open = on
        self.arrow.set_open(on)
        self.body.setVisible(on)
        self.toggled.emit(on)


# --------------------------------------------------------------------------------------- pop-in

def pop_in(widgets, stagger_ms: int = 60, duration_ms: int = 700) -> list:
    """Panes pop in once: from transparent and 18 px lower, springing into place, staggered.
    Returns the animations (kept alive by their widgets). Nothing happens with Reduce motion."""
    started = []
    if motion.reduced():
        return started
    for n, w in enumerate(widgets):
        if w is None or not w.isVisible():
            continue
        effect = QGraphicsOpacityEffect(w)
        effect.setOpacity(0.0)
        w.setGraphicsEffect(effect)
        anim = QVariantAnimation(w)
        anim.setDuration(int(duration_ms))
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(SPRING)
        base = {"pos": w.pos()}

        def step(v, w=w, effect=effect, base=base):
            try:
                t = float(v)
                effect.setOpacity(max(0.0, min(1.0, t * 1.4)))
                b = base["pos"]
                w.move(b.x(), b.y() + int(round(18.0 * (1.0 - t))))
            except RuntimeError:
                pass    # the widget was deleted meanwhile

        def done(w=w, effect=effect, base=base):
            try:
                w.move(base["pos"])
                if w.graphicsEffect() is effect:
                    w.setGraphicsEffect(None)
            except RuntimeError:
                pass    # the widget was deleted meanwhile

        anim.valueChanged.connect(step)
        anim.finished.connect(done)

        def go(anim=anim, w=w, base=base):
            try:
                base["pos"] = w.pos()
                w.move(base["pos"].x(), base["pos"].y() + 18)
                anim.start()
            except RuntimeError:
                pass

        QTimer.singleShot(int(n * stagger_ms), go)
        started.append(anim)
    return started


# --------------------------------------------------------------------------------- colour swatches

class ColourSwatches(QWidget):
    """Settings > Appearance > Colour: the four presets as round swatches with their names. The selected one has a
    ring. Each swatch shows its four role colours (primary half, secondary and tertiary quarters, warm centre) as
    they look in the current theme."""

    presetChanged = pyqtSignal(str)

    CELL_W, CELL_H, DISC = 84, 72, 36

    def __init__(self, parent=None):
        super().__init__(parent)
        self._names = list(theme.PRESET_NAMES)
        self._current = theme.DEFAULT_PRESET
        self._hover = -1
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setAccessibleName("Colour")
        self.setToolTip("The colour set of the whole app. Applies at once.")

    def names(self) -> list[str]:
        return list(self._names)

    def currentPreset(self) -> str:
        return self._current

    def setCurrentPreset(self, name: str) -> None:
        if name in self._names and name != self._current:
            self._current = name
            self.update()
            self.presetChanged.emit(name)

    def sizeHint(self) -> QSize:
        return QSize(self.CELL_W * len(self._names), self.CELL_H)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def swatch_rect(self, name: str) -> QRectF:
        """The round swatch of a preset, in widget coordinates."""
        i = self._names.index(name)
        x = i * self.CELL_W + (self.CELL_W - self.DISC) / 2.0
        return QRectF(x, 7.0, float(self.DISC), float(self.DISC))

    def _cell_at(self, x: float) -> int:
        i = int(x // self.CELL_W)
        return i if 0 <= i < len(self._names) else -1

    @guarded
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            i = self._cell_at(event.position().x())
            if i >= 0:
                self.setCurrentPreset(self._names[i])
        event.accept()

    @guarded
    def mouseMoveEvent(self, event) -> None:
        i = self._cell_at(event.position().x())
        if i != self._hover:
            self._hover = i
            self.update()

    def leaveEvent(self, event) -> None:
        self._hover = -1
        self.update()
        super().leaveEvent(event)

    @guarded
    def keyPressEvent(self, event) -> None:
        k = event.key()
        i = self._names.index(self._current)
        if k in (Qt.Key.Key_Left, Qt.Key.Key_Up):
            self.setCurrentPreset(self._names[max(0, i - 1)])
        elif k in (Qt.Key.Key_Right, Qt.Key.Key_Down):
            self.setCurrentPreset(self._names[min(len(self._names) - 1, i + 1)])
        else:
            super().keyPressEvent(event)

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            th = theme.current()
            for i, name in enumerate(self._names):
                t = theme.build_tokens(th, name)
                r = self.swatch_rect(name)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(t["primary"]))
                p.drawPie(r, 90 * 16, 180 * 16)
                p.setBrush(QColor(t["secondary"]))
                p.drawPie(r, 90 * 16, -90 * 16)
                p.setBrush(QColor(t["tertiary"]))
                p.drawPie(r, 0, -90 * 16)
                p.setBrush(QColor(t["warm"]))
                p.setPen(QPen(qcolor("panel"), 2.0))
                p.drawEllipse(r.center(), r.width() * 0.16, r.width() * 0.16)
                sel = name == self._current
                if sel or i == self._hover:
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.setPen(QPen(qcolor("text") if sel else qcolor("faint"), 2.0))
                    p.drawEllipse(r.adjusted(-4.5, -4.5, 4.5, 4.5))
                f = _font(12, QFont.Weight.DemiBold, self.font())
                p.setFont(f)
                p.setPen(qcolor("text") if sel else qcolor("muted"))
                p.drawText(QRectF(i * self.CELL_W, r.bottom() + 8, self.CELL_W, 18),
                           int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop), name)
            if self.hasFocus():
                i = self._names.index(self._current)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(qcolor("primary_text"), 1.4))
                p.drawRoundedRect(QRectF(i * self.CELL_W + 4, 1, self.CELL_W - 8, self.CELL_H - 3), 9, 9)
        finally:
            p.end()


class ElidedLabel(QLabel):
    """A one-line label that never asks for more room than it is given: `text()` is the full string, what is drawn
    is cut with an ellipsis. For the status bar and the chord name, where a long message must not widen the window."""

    def __init__(self, text: str = "", parent=None, token: str = "muted", px: int = 12,
                 align=Qt.AlignmentFlag.AlignLeft, max_width: int = 0):
        super().__init__(text, parent)
        self._token = token
        self._align = align
        self._max_width = int(max_width)       # 0: take no room of its own; >0: as wide as the text, up to this
        # Expanding + a 1 px minimum: it takes what the stretch gives it and can be squeezed down to nothing,
        # while a label with a max_width asks for its text (Preferred) and is squeezed only when there is no room
        pol = QSizePolicy.Policy.Preferred if self._max_width else QSizePolicy.Policy.Expanding
        self.setSizePolicy(pol, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(1)
        self.setFont(_font(px, QFont.Weight.DemiBold, self.font()))

    def set_token(self, token: str) -> None:
        if token != self._token:
            self._token = token
            self.update()

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(self.font())
        w = 1
        if self._max_width:
            w = min(self._max_width, fm.horizontalAdvance(" ".join(self.text().split())) + 6) if self.text() else 1
        return QSize(w, fm.height() + 4)

    def minimumSizeHint(self) -> QSize:
        return QSize(1, QFontMetrics(self.font()).height() + 4)

    def setText(self, text: str) -> None:
        if text != self.text():
            super().setText(text)
            if self._max_width:
                self.updateGeometry()
            self.update()

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            p.setFont(self.font())
            p.setPen(qcolor(self._token))
            fm = QFontMetrics(self.font())
            flat = " ".join(self.text().split())
            p.drawText(QRectF(self.rect()), int(self._align | Qt.AlignmentFlag.AlignVCenter),
                       fm.elidedText(flat, Qt.TextElideMode.ElideRight, self.width()))
        finally:
            p.end()
