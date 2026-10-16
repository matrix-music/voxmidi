"""PianoKeyboard: MIDI notes 36..84 (C2..C6) fitted to the widget width.

Pure painting + hit-testing widget. The window feeds it through `set_allowed_mask`, `set_muted`,
`set_active` (the melody note, primary) and `set_chord_notes` (the chord, tertiary); a click on a key emits
`noteClicked(note)` and the window decides what that means (toggle a mute).
"""

from __future__ import annotations

import logging

import numpy as np
from PyQt6.QtCore import QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import QSizePolicy, QWidget

from ..dsp.notes import note_name
from . import theme
from .guard import guarded
from .theme import fill_panel, opaque_on_panel, qcolor

log = logging.getLogger(__name__)

FIRST_NOTE, LAST_NOTE = 36, 84  # C2 .. C6 inclusive
_WHITE_PCS = (0, 2, 4, 5, 7, 9, 11)

_KEY_CACHE: dict = {}


def _key_colors() -> dict:
    """The neutral key colours of the current theme (cached per theme change)."""
    ver = theme.version()
    cols = _KEY_CACHE.get(ver)
    if cols is None:
        _KEY_CACHE.clear()
        if theme.current() == "Dark":
            cols = {"white_in": QColor("#dfe1e6"), "white_out": qcolor("raised"), "black_in": QColor("#50525a"),
                    "black_out": qcolor("window"), "edge": qcolor("window"), "label": QColor("#6a6c74")}
        else:
            cols = {"white_in": qcolor("raised"), "white_out": qcolor("line"), "black_in": QColor("#33353b"),
                    "black_out": QColor("#aeb1b9"), "edge": QColor("#b5b8c0"), "label": QColor("#8b8e96")}
        cols["muted_fill"] = QColor(qcolor("bad"))
        cols["muted_fill"].setAlphaF(0.30)
        _KEY_CACHE[ver] = cols
    return cols


class PianoKeyboard(QWidget):
    noteClicked = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._allowed = np.ones(128, dtype=bool)
        self._muted_pcs: frozenset[int] = frozenset()
        self._muted_notes: frozenset[int] = frozenset()
        self._active: int | None = None
        self._chord: frozenset[int] = frozenset()
        self._layer: QPixmap | None = None
        self._layer_key: tuple = ()
        self._white = [n for n in range(FIRST_NOTE, LAST_NOTE + 1) if n % 12 in _WHITE_PCS]
        self._white_index = {n: i for i, n in enumerate(self._white)}
        opaque_on_panel(self)
        self.setMinimumSize(240, 56)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(76)
        self.setToolTip("Click a key to mute / unmute that single note.")

    def sizeHint(self):
        return QSize(560, 76)

    # -- plain setter API -----------------------------------------------------

    def set_allowed_mask(self, mask) -> None:
        """bool[128] (per MIDI note) or bool[12] (per pitch class)."""
        m = np.asarray(mask, dtype=bool)
        if m.shape == (12,):
            m = np.array([m[n % 12] for n in range(128)], dtype=bool)
        elif m.shape != (128,):
            raise ValueError("allowed mask needs 12 or 128 booleans")
        self._allowed = m.copy()
        self.update()

    def set_muted(self, pcs=(), notes=()) -> None:
        self._muted_pcs = frozenset(int(p) % 12 for p in pcs)
        self._muted_notes = frozenset(int(n) for n in notes)
        self.update()

    def set_active(self, note: int | None) -> None:
        """The melody note (primary)."""
        note = None if note is None else int(note)
        if note != self._active:
            self._active = note
            self.update()

    def set_chord_notes(self, notes) -> None:
        """The MIDI notes of the chord sounding now (tertiary)."""
        new = frozenset(int(n) for n in (notes or ()) if FIRST_NOTE <= int(n) <= LAST_NOTE)
        if new != self._chord:
            self._chord = new
            self.update()

    # -- geometry -------------------------------------------------------------

    def key_rect(self, note: int) -> QRectF:
        """Rectangle of one key (black keys overlap the white ones)."""
        w, h = float(self.width()), float(self.height())
        ww = w / len(self._white)
        if note % 12 in _WHITE_PCS:
            return QRectF(self._white_index[note] * ww, 0.0, ww, h)
        left = self._white_index[note - 1] + 1  # boundary after the white key below
        bw = ww * 0.62
        return QRectF(left * ww - bw / 2.0, 0.0, bw, h * 0.62)

    def note_at(self, x: float, y: float) -> int | None:
        black = [n for n in range(FIRST_NOTE, LAST_NOTE + 1) if n % 12 not in _WHITE_PCS]
        for n in black:  # black keys sit on top: test them first
            if self.key_rect(n).contains(x, y):
                return n
        for n in self._white:
            if self.key_rect(n).contains(x, y):
                return n
        return None

    def mousePressEvent(self, event) -> None:
        try:
            if event.button() == Qt.MouseButton.LeftButton:
                pos = event.position()
                n = self.note_at(pos.x(), pos.y())
                if n is not None:
                    self.noteClicked.emit(n)
        except Exception:
            log.exception("piano click failed")

    # -- painting -------------------------------------------------------------

    def _is_muted(self, n: int) -> bool:
        return n in self._muted_notes or (n % 12) in self._muted_pcs

    def _paint_key(self, p: QPainter, n: int, font: QFont, state: str = "idle") -> None:
        """state: idle | melody | chord"""
        r = self.key_rect(n)
        white = n % 12 in _WHITE_PCS
        in_key = bool(self._allowed[n])
        muted = self._is_muted(n)
        c = _key_colors()
        if state == "melody":
            fill = qcolor("primary")
        elif state == "chord":
            fill = qcolor("tertiary")
        elif muted:
            fill = c["muted_fill"] if not white else _blend(c["white_in"] if in_key else c["white_out"],
                                                              c["muted_fill"])
        elif white:
            fill = c["white_in"] if in_key else c["white_out"]
        else:
            fill = c["black_in"] if in_key else c["black_out"]
        rr = r.adjusted(0.6, 0.0, -0.6, -0.6) if white else r.adjusted(0.0, 0.0, 0.0, 0.0)
        path = QPainterPath()
        rad = 3.0 if white else 2.5
        path.moveTo(rr.left(), rr.top())
        path.lineTo(rr.right(), rr.top())
        path.lineTo(rr.right(), rr.bottom() - rad)
        path.quadTo(rr.right(), rr.bottom(), rr.right() - rad, rr.bottom())
        path.lineTo(rr.left() + rad, rr.bottom())
        path.quadTo(rr.left(), rr.bottom(), rr.left(), rr.bottom() - rad)
        path.closeSubpath()
        p.setPen(QPen(c["edge"], 0.9))
        p.setBrush(fill)
        p.drawPath(path)
        if muted:
            m = min(r.width() * 0.22, 7.0)
            cx, cy = r.center().x(), r.top() + r.height() * (0.34 if not white else 0.6)
            p.setPen(QPen(qcolor("bad"), 1.8))
            p.drawLine(int(cx - m), int(cy - m), int(cx + m), int(cy + m))
            p.drawLine(int(cx - m), int(cy + m), int(cx + m), int(cy - m))
        if n % 12 == 0:  # octave label on every C
            p.setFont(font)
            if state == "melody":
                p.setPen(qcolor("on_primary"))
            elif state == "chord":
                p.setPen(qcolor("on_tertiary"))
            else:
                p.setPen(c["label"])
            p.drawText(QRectF(r.left(), r.bottom() - 17, r.width(), 15), Qt.AlignmentFlag.AlignCenter,
                       note_name(n))

    def _static_layer(self) -> QPixmap:
        """All the keys except the sounding ones, drawn once and re-used until the key, the mutes, the size or
        the theme change (a note change then only redraws a few keys)."""
        dpr = self.devicePixelRatioF()
        key = (self.width(), self.height(), dpr, theme.version(), self._allowed.tobytes(), self._muted_pcs,
               self._muted_notes)
        if self._layer is not None and self._layer_key == key:
            return self._layer
        pix = QPixmap(int(self.width() * dpr), int(self.height() * dpr))
        pix.setDevicePixelRatio(dpr)
        pix.fill(Qt.GlobalColor.transparent)
        q = QPainter(pix)
        try:
            q.setRenderHint(QPainter.RenderHint.Antialiasing)
            font = QFont(self.font())
            font.setPixelSize(10)
            for n in self._white:
                self._paint_key(q, n, font)
            for n in range(FIRST_NOTE, LAST_NOTE + 1):
                if n % 12 not in _WHITE_PCS:
                    self._paint_key(q, n, font)
        finally:
            q.end()
        self._layer, self._layer_key = pix, key
        return pix

    def _state_of(self, n: int) -> str:
        if n == self._active:
            return "melody"
        if n in self._chord:
            return "chord"
        return "idle"

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            fill_panel(p, event)
            p.drawPixmap(0, 0, self._static_layer())
            lit = set(self._chord)
            if self._active is not None:
                lit.add(self._active)
            lit = {n for n in lit if FIRST_NOTE <= n <= LAST_NOTE}
            if lit:
                font = QFont(self.font())
                font.setPixelSize(10)
                whites = sorted(n for n in lit if n % 12 in _WHITE_PCS)
                blacks = sorted(n for n in lit if n % 12 not in _WHITE_PCS)
                for n in whites:
                    self._paint_key(p, n, font, self._state_of(n))
                # the black keys that overlap a lit white key go back on top (lit or not)
                over = {b for n in whites for b in (n - 1, n + 1)
                        if FIRST_NOTE <= b <= LAST_NOTE and b % 12 not in _WHITE_PCS}
                for b in sorted(over | set(blacks)):
                    self._paint_key(p, b, font, self._state_of(b))
        finally:
            p.end()


def _blend(a: QColor, b: QColor) -> QColor:
    t = b.alphaF()
    return QColor.fromRgbF(a.redF() * (1 - t) + b.redF() * t, a.greenF() * (1 - t) + b.greenF() * t,
                           a.blueF() * (1 - t) + b.blueF() * t)
