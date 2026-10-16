"""MIDI Capture in the window: the Rec button, the take sheet and the takes folder.

* `RecButton` (top bar, beside Start/Stop) starts and stops a take (Ctrl+R). While recording it pulses a ring
  and a readout shows "mm:ss . N notes"; the status bar gets a red "REC mm:ss" light.
* When a take finishes (Rec again, Stop, the engine stopped, the 1 h limit) it is saved to
  <user data>/VoxMIDI/takes as played, and the `TakeSheet` opens under the Rec button: a piano-roll preview,
  the key choice (As played / Suggested / Pick, the preview follows it), the tempo, a tile to drag the .mid
  into FL Studio, Save .mid... and Discard. The sheet is a child of the window (not a popup, so a drag that
  leaves the window never closes its own source) and closes with the x, Esc, Discard or the next recording.
* `CaptureMixin` is the window side (MainWindow inherits it, like WorkspaceMixin): it follows the engine
  snapshot from the 30 Hz poll without repainting anything that did not change, keeps the last few takes in
  memory and lists the last ten files (gear menu > Recent takes, and the sheet's clock button).

Colours come from the theme tokens only. Slots and paints are `guarded`.
"""

from __future__ import annotations

import logging
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import mido
from PyQt6.QtCore import QMimeData, QPoint, QPointF, QRectF, QSize, QStandardPaths, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import (QDesktopServices, QDrag, QFont, QFontMetrics, QKeySequence, QPainter, QPainterPath, QPen,
                         QPixmap, QShortcut)
from PyQt6.QtWidgets import (QAbstractButton, QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
                             QMenu, QPushButton, QSizePolicy, QVBoxLayout, QWidget)

from ..app import user_data_dir
from ..audio.analyzer import KeySettings
from ..capture import ORIGINAL, PPQ, Take
from ..chords.player import CHORD_OFF, CHORD_ON
from ..dsp.notes import NOTE_NAMES
from ..dsp.scales import CUSTOM, SCALE_NAMES
from ..triggers.processor import TRIG_ON
from . import motion, theme
from .guard import guarded
from .key_tab import confidence_label, notes_text
from .motion import SOFT, Loop
from .theme import MUTED, TEXT, FAINT, qcolor, themed
from .widgets import GlyphButton, Knob, SegmentedSwitch, _shadow

log = logging.getLogger(__name__)

SCALES_UI = tuple(s for s in SCALE_NAMES if s != CUSTOM)       # the scale list of the Key controls
TEMPO_MIN, TEMPO_MAX, TEMPO_DEFAULT = 20, 400, 120
TEMPO_KEY = "capture_tempo"
SAVE_DIR_KEY = "capture_save_dir"
TAKE_MEMORY = 5               # takes kept in memory (the panel can reopen them); older ones are files only
RECENT_FILES = 10             # files listed in the Recent takes menu
READOUT_EVERY_S = 1.0         # the elapsed readout changes at most once a second
LIMIT_TEXT = "The take stopped at the 1 hour limit and is saved."

_SHORT_SCALE = {"Natural minor": "minor", "Harmonic minor": "harmonic minor", "Melodic minor": "melodic minor",
                "Major pentatonic": "major pent.", "Minor pentatonic": "minor pent."}
_KEY_INDEX = {"original": 0, "suggested": 1, "pick": 2}


# ------------------------------------------------------------------------------------------- helpers

def key_label(root: int, scale: str) -> str:
    """'D major', 'A natural minor' ..."""
    return f"{NOTE_NAMES[int(root) % 12]} {scale[:1].lower()}{scale[1:]}"


def _short_key_label(root: int, scale: str) -> str:
    return f"{NOTE_NAMES[int(root) % 12]} {_SHORT_SCALE.get(scale, scale[:1].lower() + scale[1:])}"


def fmt_clock(seconds: float) -> str:
    """mm:ss (the recording readout)."""
    s = max(0, int(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


def fmt_duration(seconds: float) -> str:
    """m:ss (a finished take)."""
    s = max(0, int(round(seconds)))
    return f"{s // 60}:{s % 60:02d}"


def _plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else (many or one + 's')}"


def safe_name(text: str) -> str:
    """A file-name piece: no characters Windows refuses."""
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "-", text).strip()


def take_is_empty(take: Take) -> bool:
    return not take.notes and not take.events


def take_counts(take: Take) -> tuple[int, int, int]:
    """(melody notes, chord changes, trigger hits). A chord change = a moment at which chord notes start."""
    chord_moments = {round(e[0], 3) for e in take.events if e[1] == CHORD_ON}
    hits = sum(1 for e in take.events if e[1] == TRIG_ON)
    return len(take.notes), len(chord_moments), hits


@dataclass
class RollData:
    """What the preview draws: (start, end, note) tuples in seconds, plus trigger hit times."""
    seconds: float = 0.0
    melody: list = field(default_factory=list)
    chords: list = field(default_factory=list)
    hits: list = field(default_factory=list)

    def empty(self) -> bool:
        return not (self.melody or self.chords or self.hits)


def _chord_segments(events, end: float) -> list:
    open_: dict[int, float] = {}
    out = []
    for t, kind, a, _b in events:
        if kind == CHORD_ON:
            if a in open_:
                out.append((open_.pop(a), t, a))
            open_[a] = t
        elif kind == CHORD_OFF and a in open_:
            out.append((open_.pop(a), t, a))
    out.extend((s, max(end, s), n) for n, s in open_.items())
    return out


def _chords_of_file(mid: mido.MidiFile, channel: int, tempo_bpm: float) -> list:
    """The (start, end, note) chord segments of a Take.to_midifile() result (its 'Chords' track)."""
    tps = PPQ * tempo_bpm / 60.0
    for tr in mid.tracks:
        if not any(m.is_meta and m.type == "track_name" and m.name == "Chords" for m in tr):
            continue
        t, open_, out = 0, {}, []
        for m in tr:
            t += m.time
            if m.is_meta:
                continue
            if m.type == "note_on" and m.velocity > 0:
                open_[m.note] = t
            elif m.type in ("note_off", "note_on") and m.note in open_:
                out.append((open_.pop(m.note) / tps, t / tps, m.note))
        return out
    return []


def build_roll(take: Take, key=ORIGINAL) -> RollData:
    """The take as the file will contain it for `key` (ORIGINAL or a KeySettings). Melody and chords follow the
    re-snap (the chords are the ones the file regenerates for the new key)."""
    end = max(take.seconds, max((n.end for n in take.notes), default=0.0))
    hits = [e[0] for e in take.events if e[1] == TRIG_ON]
    if key == ORIGINAL or key is None:
        melody = [(n.start, n.end, n.note) for n in take.notes]
        chords = _chord_segments([e for e in take.events if e[1] in (CHORD_ON, CHORD_OFF)], end)
    else:
        melody = [(n.start, n.end, n.note) for n in take.resnap(key)]
        chords = _chords_of_file(take.to_midifile(key, 120.0), take.chord_channel, 120.0) \
            if take.chord_player is not None else []
    for _s, e, _n in chords:
        end = max(end, e)
    return RollData(end, melody, chords, hits)


@dataclass
class TakeEntry:
    """A finished take held by the window: the data, when it ended and the files written for it."""
    take: Take
    stamp: datetime
    path: Path | None = None               # the auto-saved "as played" file
    files: set = field(default_factory=set)

    @property
    def counts(self) -> tuple[int, int, int]:
        return take_counts(self.take)


# ------------------------------------------------------------------------------------------ Rec button

class RecButton(QAbstractButton):
    """Round Rec button: a primary dot; while recording a stop square inside a pulsing primary ring."""

    SIZE = 42
    R = 14.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self._recording = False
        self._hover = False
        self._q = 1.0                                   # the ring's progress 0..1 (1 = faded out)
        self._loop = Loop(self, 1500, self._on_phase)
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAccessibleName("Record a take")
        self.setToolTip("Press Start first")
        self.setEnabled(False)

    def isRecording(self) -> bool:
        return self._recording

    def set_recording(self, on: bool) -> None:
        on = bool(on)
        if on == self._recording:
            return
        self._recording = on
        self._q = 1.0
        self._loop.set_active(on and self.isVisible())
        self.update()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._loop.set_active(self._recording)

    def hideEvent(self, event) -> None:
        self._loop.set_active(False)
        super().hideEvent(event)

    def _on_phase(self, ph: float) -> None:
        q = SOFT.valueForProgress(min(1.0, ph / 0.75))
        if q >= 1.0 and self._q >= 1.0:
            return                                      # the ring has faded out and waits for the next pulse
        self._q = q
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
            c = QPointF(self.width() / 2.0, self.height() / 2.0)
            r = self.R
            if self._recording:
                p.setPen(Qt.PenStyle.NoPen)
                if self._loop.active and not motion.reduced():
                    col = qcolor("primary_weak")
                    col.setAlphaF(col.alphaF() * (1.0 - self._q))
                    p.setBrush(col)
                    p.drawEllipse(c, r + 1.0 + 6.0 * self._q, r + 1.0 + 6.0 * self._q)
                else:
                    p.setBrush(qcolor("primary_weak"))        # Reduce motion: a steady ring
                    p.drawEllipse(c, r + 4.0, r + 4.0)
            disc = QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r)
            _shadow(p, disc, r)
            p.setBrush(qcolor("raised").lighter(108) if self._hover and self.isEnabled() else qcolor("raised"))
            p.setPen(QPen(qcolor("primary") if self._recording else qcolor("line"), 1.5 if self._recording else 1.0))
            p.drawEllipse(disc)
            p.setPen(Qt.PenStyle.NoPen)
            if self._recording:
                p.setBrush(qcolor("primary"))
                p.drawRoundedRect(QRectF(c.x() - 5.0, c.y() - 5.0, 10.0, 10.0), 2.5, 2.5)
            else:
                p.setBrush(qcolor("primary") if self.isEnabled() else qcolor("faint"))
                dr = 6.4 if self._hover and self.isEnabled() else 5.8
                p.drawEllipse(c, dr, dr)
            if self.hasFocus():
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(qcolor("primary_text"), 1.4))
                p.drawEllipse(c, r + 3.0, r + 3.0)
        finally:
            p.end()


class RecLight(QWidget):
    """The status bar's red '● REC mm:ss' light."""

    def __init__(self, parent=None):
        super().__init__(parent)
        f = QFont(self.font())
        f.setPixelSize(12)
        f.setWeight(QFont.Weight.DemiBold)
        self.setFont(f)
        self._time = "00:00"
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setToolTip("A take is being recorded (Ctrl+R stops it).")

    def text(self) -> str:
        return f"REC {self._time}"

    def set_time(self, text: str) -> None:
        if text != self._time:
            self._time = text
            self.update()

    def sizeHint(self) -> QSize:
        return QSize(QFontMetrics(self.font()).horizontalAdvance("REC 00:00") + 24, 22)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            cy = self.height() / 2.0
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor("bad"))
            p.drawEllipse(QPointF(6.5, cy), 3.8, 3.8)
            p.setFont(self.font())
            p.setPen(qcolor("text"))
            p.drawText(QRectF(17, 0, self.width() - 17, self.height()),
                       int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self.text())
        finally:
            p.end()


# ---------------------------------------------------------------------------------------- the preview

class StatChip(QWidget):
    """A role-colour dot and a count ('18 notes'): it doubles as the legend of the preview."""

    def __init__(self, role: str, parent=None):
        super().__init__(parent)
        self._role = role
        self._text = ""
        f = QFont(self.font())
        f.setPixelSize(12)
        f.setWeight(QFont.Weight.DemiBold)
        self.setFont(f)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def text(self) -> str:
        return self._text

    def set_text(self, text: str) -> None:
        if text != self._text:
            self._text = text
            self.updateGeometry()
            self.update()

    def sizeHint(self) -> QSize:
        return QSize(QFontMetrics(self.font()).horizontalAdvance(self._text) + 18, 20)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            cy = self.height() / 2.0
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor(self._role))
            p.drawEllipse(QPointF(4.5, cy), 3.5, 3.5)
            p.setFont(self.font())
            p.setPen(qcolor("muted"))
            p.drawText(QRectF(13, 0, self.width() - 13, self.height()),
                       int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self._text)
        finally:
            p.end()


class TakeRoll(QWidget):
    """A small piano roll of the take: melody in primary, chords in tertiary, trigger ticks in secondary.
    Painted once into a cached pixmap; it repaints only when the data, the size or the theme change."""

    PAD = 9

    def __init__(self, parent=None):
        super().__init__(parent)
        self._data: RollData | None = None
        self._version = 0
        self._layer: QPixmap | None = None
        self._layer_key: tuple = ()
        self.renders = 0                                # pixmap renders so far (tests)
        self.setFixedHeight(104)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName("Take preview")

    def data(self) -> RollData | None:
        return self._data

    def set_data(self, data: RollData | None) -> None:
        self._data = data
        self._version += 1
        self._layer = None
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(400, 104)

    def _render(self, w: int, h: int, dpr: float) -> QPixmap:
        pix = QPixmap(int(w * dpr), int(h * dpr))
        pix.setDevicePixelRatio(dpr)
        pix.fill(Qt.GlobalColor.transparent)
        q = QPainter(pix)
        try:
            q.setRenderHint(QPainter.RenderHint.Antialiasing)
            q.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            body = QRectF(0, 0, w, h)
            q.setPen(Qt.PenStyle.NoPen)
            q.setBrush(qcolor("recess"))
            q.drawRoundedRect(body, 10, 10)
            f = QFont(self.font())
            f.setPixelSize(10)
            f.setWeight(QFont.Weight.DemiBold)
            q.setFont(f)
            d = self._data
            if d is None or d.empty():
                q.setPen(qcolor("faint"))
                q.drawText(body, int(Qt.AlignmentFlag.AlignCenter), "Nothing was captured")
                return pix
            pad = float(self.PAD)
            axis_h = 13.0
            trig_h = 11.0 if d.hits else 0.0
            plot = QRectF(pad, pad, w - 2 * pad, h - 2 * pad - axis_h - (trig_h + 3.0 if trig_h else 0.0))
            total = max(0.5, d.seconds)
            pitches = [n for _s, _e, n in d.melody] + [n for _s, _e, n in d.chords]
            if pitches:
                lo, hi = min(pitches), max(pitches)
            else:
                lo = hi = 60
            if hi - lo < 11:                              # at least an octave tall: short phrases keep their scale
                mid = (hi + lo) / 2.0
                lo, hi = int(mid - 5.5), int(mid + 6.5)
            lo -= 1
            hi += 1
            span = float(hi - lo + 1)
            row = plot.height() / span

            def y_of(note: float) -> float:
                return plot.bottom() - (note - lo + 1) * row

            def x_of(t: float) -> float:
                return plot.left() + max(0.0, min(1.0, t / total)) * plot.width()

            grid = qcolor("line")
            grid.setAlphaF(0.55)
            q.setPen(QPen(grid, 0.7))
            for n in range(lo, hi + 1):
                if n % 12 == 0:                           # a line at every C
                    q.drawLine(QPointF(plot.left(), y_of(n) + row / 2.0), QPointF(plot.right(), y_of(n) + row / 2.0))
            q.setPen(Qt.PenStyle.NoPen)
            chord = qcolor("tertiary")
            chord.setAlphaF(0.62)
            q.setBrush(chord)
            ch_h = max(2.0, row * 0.5)
            for s, e, n in d.chords:
                x0, x1 = x_of(s), x_of(e)
                q.drawRoundedRect(QRectF(x0, y_of(n) + (row - ch_h) / 2.0, max(2.0, x1 - x0), ch_h), 1.5, 1.5)
            q.setBrush(qcolor("primary"))
            m_h = max(2.5, min(row * 0.84, 9.0))
            for s, e, n in d.melody:
                x0, x1 = x_of(s), x_of(e)
                q.drawRoundedRect(QRectF(x0, y_of(n) + (row - m_h) / 2.0, max(2.0, x1 - x0), m_h), 2.0, 2.0)
            if d.hits:
                q.setBrush(qcolor("secondary"))
                ty = plot.bottom() + 3.0
                for t in d.hits:
                    q.drawRoundedRect(QRectF(x_of(t) - 0.9, ty, 1.8, trig_h), 0.9, 0.9)
            q.setPen(qcolor("faint"))
            ay = h - pad - axis_h + 2.0
            q.drawText(QRectF(pad, ay, 60, axis_h), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                       "0:00")
            q.drawText(QRectF(w - pad - 60, ay, 60, axis_h),
                       int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), fmt_duration(total))
        finally:
            q.end()
        return pix

    @guarded
    def paintEvent(self, event) -> None:
        w, h, dpr = self.width(), self.height(), self.devicePixelRatioF()
        key = (w, h, dpr, theme.version(), self._version)
        if self._layer is None or self._layer_key != key:
            self._layer = self._render(w, h, dpr)
            self._layer_key = key
            self.renders += 1
        p = QPainter(self)
        try:
            p.drawPixmap(0, 0, self._layer)
        finally:
            p.end()


# ---------------------------------------------------------------------------------------------- drag tile

class DragTile(QWidget):
    """'Drag into FL Studio': press and drag it to write the take as a .mid file and drop that file anywhere
    (FL Studio, Explorer). `dragRequested` fires once the mouse has moved past the drag distance."""

    dragRequested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._sub = ""
        self._pressed = False
        self._press_pos = QPoint()
        self._hover = False
        self.drags = 0                                   # drags started (tests)
        self.setFixedHeight(62)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setAccessibleName("Drag the take into FL Studio")
        self.setToolTip("Press and drag this into FL Studio (playlist, piano roll or channel rack),\n"
                        "or onto the desktop or a folder, to drop the take as a .mid file.")

    def sub_text(self) -> str:
        return self._sub

    def set_sub(self, text: str) -> None:
        if text != self._sub:
            self._sub = text
            self.update()

    def sizeHint(self) -> QSize:
        return QSize(400, 62)

    def enterEvent(self, event) -> None:
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        self.setCursor(Qt.CursorShape.OpenHandCursor if self.isEnabled() else Qt.CursorShape.ArrowCursor)

    @guarded
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self._pressed = True
            self._press_pos = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        event.accept()

    @guarded
    def mouseMoveEvent(self, event) -> None:
        if self._pressed and self.isEnabled():
            d = event.position().toPoint() - self._press_pos
            if d.manhattanLength() >= QApplication.startDragDistance():
                self._pressed = False
                self.dragRequested.emit()
                self.setCursor(Qt.CursorShape.OpenHandCursor)
        event.accept()

    @guarded
    def mouseReleaseEvent(self, event) -> None:
        self._pressed = False
        if self.isEnabled():
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        event.accept()

    def start_drag(self, path) -> None:
        """Start the OS drag of `path` as a file drop (text/uri-list with one file URL)."""
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(path))])
        drag = QDrag(self)
        drag.setMimeData(mime)
        pix = self.grab()
        if pix.width() > 240:
            pix = pix.scaledToWidth(240, Qt.TransformationMode.SmoothTransformation)
        drag.setPixmap(pix)
        drag.setHotSpot(QPoint(pix.width() // 2, pix.height() // 2))
        self.drags += 1
        drag.exec(Qt.DropAction.CopyAction)

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            if not self.isEnabled():
                p.setOpacity(0.5)
            r = QRectF(self.rect()).adjusted(1, 1, -1, -2)
            _shadow(p, r, 12, 50)
            p.setBrush(qcolor("raised").lighter(108) if self._hover and self.isEnabled() else qcolor("raised"))
            p.setPen(QPen(qcolor("primary") if self._hover and self.isEnabled() else qcolor("line"), 1.0))
            p.drawRoundedRect(r, 12, 12)
            self._paint_file_glyph(p, QRectF(r.left() + 14, r.top() + 10, 34, 40))
            p.setFont(self._f(14, QFont.Weight.DemiBold))
            p.setPen(qcolor("text"))
            tx = r.left() + 60
            p.drawText(QRectF(tx, r.top() + 10, r.width() - 100, 20),
                       int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), "Drag into FL Studio")
            p.setFont(self._f(12, QFont.Weight.Normal))
            p.setPen(qcolor("muted"))
            fm = QFontMetrics(p.font())
            p.drawText(QRectF(tx, r.top() + 31, r.width() - 100, 18),
                       int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                       fm.elidedText(self._sub, Qt.TextElideMode.ElideRight, int(r.width() - 100)))
            gx, gy = r.right() - 22, r.center().y()
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor("faint"))
            for dx in (-3.5, 3.5):
                for dy in (-7.0, 0.0, 7.0):
                    p.drawEllipse(QPointF(gx + dx, gy + dy), 1.4, 1.4)
        finally:
            p.end()

    def _f(self, px: int, weight: QFont.Weight) -> QFont:
        f = QFont(self.font())
        f.setPixelSize(px)
        f.setWeight(weight)
        return f

    @staticmethod
    def _paint_file_glyph(p: QPainter, r: QRectF) -> None:
        """A page with a folded corner and a few note bars inside: our own 'MIDI file' mark."""
        fold = 10.0
        page = QPainterPath()
        page.moveTo(r.left(), r.top() + 3)
        page.quadTo(r.left(), r.top(), r.left() + 3, r.top())
        page.lineTo(r.right() - fold, r.top())
        page.lineTo(r.right(), r.top() + fold)
        page.lineTo(r.right(), r.bottom() - 3)
        page.quadTo(r.right(), r.bottom(), r.right() - 3, r.bottom())
        page.lineTo(r.left() + 3, r.bottom())
        page.quadTo(r.left(), r.bottom(), r.left(), r.bottom() - 3)
        page.closeSubpath()
        p.setPen(QPen(qcolor("muted"), 1.4))
        p.setBrush(qcolor("recess"))
        p.drawPath(page)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawLine(QPointF(r.right() - fold, r.top()), QPointF(r.right() - fold, r.top() + fold))
        p.drawLine(QPointF(r.right() - fold, r.top() + fold), QPointF(r.right(), r.top() + fold))
        p.setPen(Qt.PenStyle.NoPen)
        bars = ((0.18, 0.60, 0.40, "primary"), (0.34, 0.50, 0.55, "primary"), (0.52, 0.66, 0.30, "tertiary"),
                (0.66, 0.46, 0.50, "primary"))
        for fx, fy, fw, role in bars:
            p.setBrush(qcolor(role))
            x = r.left() + 5 + fx * (r.width() - 14) * 0.9
            p.drawRoundedRect(QRectF(x, r.top() + 12 + fy * (r.height() - 22) * 0.9, (r.width() - 14) * fw * 0.5, 2.6),
                              1.3, 1.3)


# ------------------------------------------------------------------------------------------ the sheet

class TakeSheet(QFrame):
    """The finished-take panel: preview, key choice, tempo, drag tile, Save .mid... and Discard."""

    MARGIN = 10
    WIDTH = 452

    closed = pyqtSignal()

    def __init__(self, parent: QWidget, recent_menu: QMenu | None = None):
        super().__init__(parent)
        self.entry: TakeEntry | None = None
        self._rolls: dict = {}
        self._suggestion = None
        self.setFixedWidth(self.WIDTH)
        self.hide()
        outer = QVBoxLayout(self)
        m = self.MARGIN
        outer.setContentsMargins(m + 16, m + 12, m + 16, m + 16)
        outer.setSpacing(0)
        col = QVBoxLayout()
        col.setSpacing(10)
        outer.addLayout(col)

        # header: Take  0:42                                 [recent] [x]
        head = QHBoxLayout()
        head.setSpacing(8)
        cap = QLabel("Take")
        themed(cap, f"font-size:13px; font-weight:600; color:{MUTED};")
        head.addWidget(cap)
        self.duration_label = QLabel("0:00")
        themed(self.duration_label, f"font-size:16px; font-weight:700; color:{TEXT};")
        head.addWidget(self.duration_label)
        head.addStretch(1)
        self.recent_btn = GlyphButton("recent", "Recent takes", size=28, glyph_px=15)
        if recent_menu is not None:
            self.recent_btn.setMenu(recent_menu)
            self.recent_btn.setPopupMode(self.recent_btn.ToolButtonPopupMode.InstantPopup)
        head.addWidget(self.recent_btn)
        self.close_btn = GlyphButton("close", "Close (Esc). The take stays saved.", size=28, glyph_px=14)
        self.close_btn.clicked.connect(self.hide_sheet)
        head.addWidget(self.close_btn)
        col.addLayout(head)

        chips = QHBoxLayout()
        chips.setSpacing(6)
        self.chip_notes = StatChip("primary")
        self.chip_chords = StatChip("tertiary")
        self.chip_hits = StatChip("secondary")
        for c in (self.chip_notes, self.chip_chords, self.chip_hits):
            chips.addWidget(c)
        chips.addStretch(1)
        col.addLayout(chips)

        self.roll = TakeRoll()
        col.addWidget(self.roll)

        # key
        kcap = QLabel("Key")
        themed(kcap, f"font-size:12px; font-weight:600; color:{MUTED};")
        col.addWidget(kcap)
        col.setSpacing(6)
        self.key_switch = SegmentedSwitch()
        self.key_switch.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.key_switch.setToolTip("As played: the notes exactly as they were sent.\n"
                                   "Suggested: the melody snapped to the key that fits what you sang best.\n"
                                   "Pick: snap it to any key (the chords follow).")
        col.addWidget(self.key_switch)
        self.pick_row = QWidget()
        pr = QHBoxLayout(self.pick_row)
        pr.setContentsMargins(0, 0, 0, 0)
        pr.setSpacing(8)
        self.pick_root = QComboBox()
        self.pick_root.addItems(NOTE_NAMES)
        self.pick_root.setFixedWidth(64)
        self.pick_root.setToolTip("Key root")
        self.pick_scale = QComboBox()
        self.pick_scale.addItems(SCALES_UI)
        self.pick_scale.setToolTip("Scale")
        self.pick_scale.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.pick_scale.setMinimumContentsLength(10)
        pr.addWidget(self.pick_root)
        pr.addWidget(self.pick_scale, 1)
        col.addWidget(self.pick_row)
        self.key_hint = QLabel("")
        self.key_hint.setWordWrap(True)
        themed(self.key_hint, f"font-size:12px; color:{FAINT};")
        self.key_hint.setMinimumHeight(30)
        self.key_hint.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        col.addWidget(self.key_hint)
        col.setSpacing(10)

        # tempo
        trow = QHBoxLayout()
        trow.setSpacing(12)
        self.tempo_knob = Knob("BPM", "M")
        self.tempo_knob.setRange(TEMPO_MIN, TEMPO_MAX)
        self.tempo_knob.setDefault(TEMPO_DEFAULT)
        self.tempo_knob.setValue(TEMPO_DEFAULT)
        self.tempo_knob.setSingleStep(1)
        self.tempo_knob.setPageStep(10)
        self.tempo_knob.setAccessibleName("Tempo in BPM")
        self.tempo_knob.setFormatter(lambda v: f"{int(v)}")
        self.tempo_knob.setToolTip("Tempo written into the file. Shift = fine, double-click resets to 120.")
        trow.addWidget(self.tempo_knob)
        tv = QVBoxLayout()
        tv.setSpacing(2)
        tcap = QLabel("Tempo")
        themed(tcap, f"font-size:12px; font-weight:600; color:{MUTED};")
        tv.addWidget(tcap)
        self.tempo_hint = QLabel("Match your FL Studio project tempo, so the take lines up with the grid.")
        self.tempo_hint.setWordWrap(True)
        themed(self.tempo_hint, f"font-size:12px; color:{FAINT};")
        tv.addWidget(self.tempo_hint)
        tv.addStretch(1)
        trow.addLayout(tv, 1)
        col.addLayout(trow)

        self.drag_tile = DragTile()
        col.addWidget(self.drag_tile)

        brow = QHBoxLayout()
        brow.setSpacing(8)
        self.save_btn = QPushButton("Save .mid…")
        self.save_btn.setToolTip("Save the take as a .mid file wherever you like.")
        brow.addWidget(self.save_btn)
        brow.addStretch(1)
        self.discard_btn = QPushButton("Discard")
        self.discard_btn.setProperty("kind", "ghost")
        self.discard_btn.setToolTip("Delete this take and its saved file.")
        brow.addWidget(self.discard_btn)
        col.addLayout(brow)

        self.key_switch.currentIndexChanged.connect(self._on_key_changed)
        self.pick_root.currentIndexChanged.connect(self._on_pick_changed)
        self.pick_scale.currentIndexChanged.connect(self._on_pick_changed)
        self.tempo_knob.valueChanged.connect(self._on_tempo_changed)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self.pick_row.hide()
        self.adjustSize()

    # -- model ----------------------------------------------------------------------------------

    def tempo(self) -> int:
        return int(self.tempo_knob.value())

    def set_tempo(self, bpm: int) -> None:
        self.tempo_knob.setValue(max(TEMPO_MIN, min(TEMPO_MAX, int(bpm))))

    def isOpen(self) -> bool:
        return not self.isHidden()

    def key_choice(self) -> str:
        """'original' | 'suggested' | 'pick' (what the switch shows)."""
        i = self.key_switch.currentIndex()
        return {0: "original", 1: "suggested", 2: "pick"}.get(i, "original")

    def suggestion(self):
        return self._suggestion

    def key_spec(self):
        """What to pass to Take.save / to_midifile: ORIGINAL or a KeySettings."""
        choice = self.key_choice()
        if choice == "suggested" and self._suggestion is not None:
            return KeySettings(self._suggestion.root, self._suggestion.scale)
        if choice == "pick":
            return KeySettings(self.pick_root.currentIndex(), self.pick_scale.currentText())
        return ORIGINAL

    def key_name(self) -> str:
        """The key as it goes in a file name and the drag tile: 'as played' or 'D major'."""
        spec = self.key_spec()
        return "as played" if spec == ORIGINAL else key_label(spec.root, spec.scale)

    def set_key_choice(self, choice: str) -> None:
        self.key_switch.setCurrentIndex(_KEY_INDEX.get(choice, 0))

    # -- showing a take -------------------------------------------------------------------------

    def show_entry(self, entry: TakeEntry) -> None:
        self.entry = entry
        self._rolls = {}
        take = entry.take
        notes, chords, hits = entry.counts
        self.duration_label.setText(fmt_duration(take.seconds))
        self.chip_notes.set_text(_plural(notes, "melody note"))
        self.chip_chords.set_text(_plural(chords, "chord change"))
        self.chip_hits.set_text(_plural(hits, "trigger hit"))
        empty = take_is_empty(take)
        try:
            self._suggestion = take.suggest_key() if take.notes else None
        except Exception:
            log.exception("could not suggest a key for the take")
            self._suggestion = None
        # key switch: As played | Suggested: D major | Pick
        for w in (self.key_switch, self.pick_root, self.pick_scale):
            w.blockSignals(True)
        self.key_switch.clear()
        self.key_switch.addItem("As played", "original")
        s = self._suggestion
        self.key_switch.addItem(f"Suggested: {_short_key_label(s.root, s.scale)}" if s is not None else "Suggested",
                                "suggested")
        self.key_switch.addItem("Pick", "pick")
        self.key_switch.setItemEnabled(1, s is not None)
        self.key_switch.setCurrentIndex(0)
        root, scale = self._default_pick(take)
        self.pick_root.setCurrentIndex(root)
        self.pick_scale.setCurrentIndex(max(0, self.pick_scale.findText(scale)))
        for w in (self.key_switch, self.pick_root, self.pick_scale):
            w.blockSignals(False)
        self.key_switch.updateGeometry()
        self.key_switch.update()
        self.drag_tile.setEnabled(not empty)
        self.save_btn.setEnabled(not empty)
        self.discard_btn.setText("Close" if empty else "Discard")
        self.discard_btn.setToolTip("Nothing was captured: close the panel." if empty
                                    else "Delete this take and its saved file.")
        self._refresh_key_ui()
        self.show()
        self.raise_()

    def _default_pick(self, take: Take) -> tuple[int, str]:
        k = take.key
        if k is not None and k.scale in SCALES_UI and k.scale != "Chromatic":
            return int(k.root) % 12, k.scale
        if self._suggestion is not None:
            return int(self._suggestion.root) % 12, self._suggestion.scale
        return 0, "Major"

    def hide_sheet(self) -> None:
        if not self.isHidden():
            self.hide()
            self.closed.emit()

    # -- reacting -------------------------------------------------------------------------------

    @guarded
    def _on_key_changed(self, *_) -> None:
        self._refresh_key_ui()

    @guarded
    def _on_pick_changed(self, *_) -> None:
        if self.key_choice() == "pick":
            self._refresh_key_ui()

    @guarded
    def _on_tempo_changed(self, *_) -> None:
        self._refresh_sub()

    def _refresh_sub(self) -> None:
        self.drag_tile.set_sub(f"{self.tempo()} BPM  ·  {self.key_name()}  ·  .mid")

    def _refresh_key_ui(self) -> None:
        choice = self.key_choice()
        self.pick_row.setVisible(choice == "pick")
        take = self.entry.take if self.entry is not None else None
        spec = self.key_spec()
        if choice == "suggested" and self._suggestion is not None:
            s = self._suggestion
            # (score is a ranking value, not a percentage: only the confidence is meaningful to show)
            self.key_hint.setText(f"Confidence {confidence_label(s.confidence)}"
                                  f" · notes {notes_text(s.root, s.scale)}")
        elif choice == "pick":
            self.key_hint.setText(f"Notes {notes_text(spec.root, spec.scale)} · the chords follow the new melody")
        else:
            k = take.key if take is not None else None
            live = "no snapping" if k is None or k.scale == "Chromatic" else (
                key_label(k.root, k.scale) if k.scale != CUSTOM else "custom key")
            tail = ""
            if self._suggestion is not None:
                s = self._suggestion
                tail = f" · suggested {key_label(s.root, s.scale)} ({confidence_label(s.confidence)} confidence)"
            self.key_hint.setText(f"Exactly as it played (key on screen then: {live}){tail}")
        self.key_hint.setToolTip(self.key_hint.text())
        self._refresh_roll(spec)
        self._refresh_sub()
        self.adjustSize()

    def _refresh_roll(self, spec) -> None:
        if self.entry is None:
            self.roll.set_data(None)
            return
        ck = "original" if spec == ORIGINAL else (spec.root, spec.scale)
        data = self._rolls.get(ck)
        if data is None:
            try:
                data = build_roll(self.entry.take, spec)
            except Exception:
                log.exception("could not build the take preview")
                data = RollData()
            self._rolls[ck] = data
        if data is not self.roll.data():
            self.roll.set_data(data)

    # -- painting -------------------------------------------------------------------------------

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            m = float(self.MARGIN)
            r = QRectF(self.rect()).adjusted(m, m, -m, -m)
            sh = qcolor("shadow")
            base = 14 if theme.current() == "Dark" else 7
            for i in range(6):
                sh.setAlpha(int(base * (6 - i) / 6.0 + 2))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(sh)
                p.drawRoundedRect(r.adjusted(-i, -i + 2, i, i + 2), 16 + i, 16 + i)
            p.setPen(QPen(qcolor("line"), 1.0))
            p.setBrush(qcolor("panel"))
            p.drawRoundedRect(r, 16, 16)
        finally:
            p.end()

    @guarded
    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.hide_sheet()
            event.accept()
        else:
            super().keyPressEvent(event)


# ----------------------------------------------------------------------------------- the window side

class CaptureMixin:
    """MainWindow behaviour for MIDI Capture. Needs: engine, settings, toast, top_bar, the central widget."""

    def _init_capture(self, takes_folder) -> None:
        self._takes_folder = takes_folder
        self._takes: list[TakeEntry] = []
        self._seen_take = getattr(self.engine, "last_take", None)   # a take from before this window is not news
        self._rec_on = False
        self._rec_text_t = 0.0
        self._limit_toasted = False
        self._ready_state: bool | None = None
        self.recent_menu = QMenu("Recent takes", self)
        self.recent_menu.aboutToShow.connect(self._rebuild_recent_menu)

    # -- construction ------------------------------------------------------------------------------

    def _build_capture_controls(self, bar: QHBoxLayout) -> None:
        """The readout and the Rec button in the top bar (they go before Start/Stop)."""
        self.rec_readout = QLabel("00:00 · 0 notes")
        themed(self.rec_readout, f"font-size:13px; font-weight:600; color:{TEXT};")
        fm = QFontMetrics(self.rec_readout.font())
        self.rec_readout.setMinimumWidth(fm.horizontalAdvance("00:00 · 000 notes") + 14)
        self.rec_readout.setToolTip("Recording: elapsed time and melody notes so far.")
        self.rec_readout.hide()
        bar.addWidget(self.rec_readout)
        self.record_btn = RecButton()
        self.record_btn.clicked.connect(self._on_record_clicked)
        bar.addWidget(self.record_btn)

    def _build_capture_sheet(self, central: QWidget) -> None:
        self.capture_sheet = TakeSheet(central, self.recent_menu)
        sheet = self.capture_sheet
        sheet.save_btn.clicked.connect(self._on_capture_save)
        sheet.discard_btn.clicked.connect(self._on_capture_discard)
        sheet.drag_tile.dragRequested.connect(self._on_capture_drag)
        sheet.tempo_knob.valueChanged.connect(self._on_capture_tempo)
        sheet.tempo_knob.sliderReleased.connect(self._flush_capture_tempo)
        sheet.closed.connect(self._on_sheet_closed)
        self._restore_capture_tempo()
        self.rec_shortcut = QShortcut(QKeySequence("Ctrl+R"), self)
        self.rec_shortcut.activated.connect(self.toggle_capture)
        self.sheet_esc = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self.sheet_esc.activated.connect(self.capture_sheet.hide_sheet)
        self.sheet_esc.setEnabled(False)

    def _build_rec_light(self) -> RecLight:
        self.rec_light = RecLight()
        self.rec_light.hide()
        return self.rec_light

    def _restore_capture_tempo(self) -> None:
        try:
            v = int(self.settings.value(TEMPO_KEY, TEMPO_DEFAULT, type=int))
        except Exception:
            v = TEMPO_DEFAULT
        if not TEMPO_MIN <= v <= TEMPO_MAX:
            v = TEMPO_DEFAULT
        knob = self.capture_sheet.tempo_knob
        knob.blockSignals(True)
        knob.setValue(v)
        knob.blockSignals(False)
        self.capture_sheet._refresh_sub()

    # -- the takes folder --------------------------------------------------------------------------

    def capture_takes_dir(self) -> Path:
        """<user data>/takes (created when the first file is written)."""
        if self._takes_folder:
            return Path(self._takes_folder)
        return user_data_dir() / "takes"

    def capture_entries(self) -> list:
        """The takes held in memory, oldest first (at most TAKE_MEMORY)."""
        return list(self._takes)

    def _write_take(self, entry: TakeEntry, key, tempo: int, key_name: str) -> Path:
        d = self.capture_takes_dir()
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"VoxMIDI take {entry.stamp:%Y-%m-%d %H-%M-%S} ({safe_name(key_name)}).mid"
        entry.take.save(path, key=key, tempo_bpm=float(tempo))
        entry.files.add(path)
        return path

    def recent_files(self) -> list:
        """The newest RECENT_FILES .mid files of the takes folder, newest first."""
        d = self.capture_takes_dir()
        try:
            files = [f for f in d.glob("*.mid") if f.is_file()]
            files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
        except OSError:
            return []
        return files[:RECENT_FILES]

    # -- Rec ---------------------------------------------------------------------------------------

    @guarded
    def _on_record_clicked(self, *_) -> None:
        self.toggle_capture()

    @guarded
    def toggle_capture(self, *_) -> None:
        """Rec button / Ctrl+R: start a take, or finish the one that is recording."""
        if self._rec_on or bool(getattr(self.engine.snapshot(), "capturing", False)):
            self._finish_capture_now()
            return
        if not (bool(self.engine.running) or bool(self.engine.snapshot().running)):
            self._toast("Press Start first - a take is recorded from live audio.")
            return
        try:
            self.engine.start_capture()
        except Exception as exc:
            log.exception("could not start the take")
            self.show_error(f"cannot record: {exc}")
            return
        self.capture_sheet.hide_sheet()          # the wheel must be free while you sing
        self._sync_capture(self.engine.snapshot())

    def _finish_capture_now(self) -> None:
        try:
            take = self.engine.stop_capture()
        except Exception as exc:
            log.exception("could not stop the take")
            self.show_error(f"cannot stop recording: {exc}")
            return
        self._register_take(take)
        self._sync_capture(self.engine.snapshot())

    def _toast(self, text: str) -> None:
        if self.toast is not None:
            try:
                self.toast.show_message(text)
            except Exception:
                log.exception("could not show the toast")

    @guarded
    def _sync_capture(self, st) -> None:
        """From the 30 Hz poll: the Rec button, the readouts and any take the engine finished. Everything is
        compared before it is touched, so an unchanged state repaints nothing."""
        capturing = bool(getattr(st, "capturing", False))
        ready = bool(getattr(st, "running", False)) or bool(self.engine.running)
        enabled = ready or capturing
        if enabled != self._ready_state:
            self._ready_state = enabled
            self.record_btn.setEnabled(enabled)
        tip = "Stop recording (Ctrl+R)" if capturing else ("Record a take (Ctrl+R)" if enabled else "Press Start first")
        if self.record_btn.toolTip() != tip:
            self.record_btn.setToolTip(tip)
        if capturing != self._rec_on:
            self._rec_on = capturing
            self._rec_text_t = 0.0
            self.record_btn.set_recording(capturing)
            self.rec_readout.setVisible(capturing)
            self.rec_light.setVisible(capturing)
            if capturing:
                self._limit_toasted = False
                self.capture_sheet.hide_sheet()
            elif getattr(st, "capture_full", False) and not self._limit_toasted:
                self._limit_toasted = True          # the engine finished the take itself at its limit
                self._toast(LIMIT_TEXT)
        if capturing:
            now = time.monotonic()
            if now - self._rec_text_t >= READOUT_EVERY_S:
                self._rec_text_t = now
                clock = fmt_clock(getattr(st, "capture_s", 0.0))
                n = int(getattr(st, "capture_notes", 0))
                text = f"{clock} · {_plural(n, 'note')}"
                if self.rec_readout.text() != text:
                    self.rec_readout.setText(text)
                self.rec_light.set_time(clock)
        self._check_new_take()

    def _check_new_take(self) -> None:
        """A take the engine finished by itself (Stop pressed, audio stopped): show it."""
        take = getattr(self.engine, "last_take", None)
        if take is not None and take is not self._seen_take and not self._rec_on:
            self._register_take(take)

    def _register_take(self, take, open_sheet: bool = True):
        if take is None or take is self._seen_take:
            return None
        self._seen_take = take
        entry = TakeEntry(take, datetime.now())
        if not take_is_empty(take):
            try:
                entry.path = self._write_take(entry, ORIGINAL, self.capture_sheet.tempo(), "as played")
            except Exception as exc:
                log.exception("could not auto-save the take")
                self.show_error(f"could not save the take to {self.capture_takes_dir()}: {exc}")
        self._takes.append(entry)
        del self._takes[:-TAKE_MEMORY]
        if getattr(take, "truncated", False) and not self._limit_toasted:
            self._limit_toasted = True
            self._toast(LIMIT_TEXT)
        if open_sheet:
            self.open_take(entry)
        return entry

    def open_take(self, entry: TakeEntry) -> None:
        self.capture_sheet.show_entry(entry)
        self._place_capture_sheet()
        self.sheet_esc.setEnabled(True)

    @guarded
    def _on_sheet_closed(self) -> None:
        self.sheet_esc.setEnabled(False)

    def _place_capture_sheet(self) -> None:
        sheet = getattr(self, "capture_sheet", None)
        if sheet is None:
            return
        central = sheet.parentWidget()
        x = central.width() - sheet.width() - 4 + sheet.MARGIN
        y = self.top_bar.geometry().bottom() - sheet.MARGIN + 6
        sheet.move(max(0, x), max(0, y))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._place_capture_sheet()

    # -- the sheet's actions -----------------------------------------------------------------------

    @guarded
    def _on_capture_tempo(self, value: int) -> None:
        try:
            self.settings.setValue(TEMPO_KEY, int(value))
            if not self.capture_sheet.tempo_knob.isSliderDown():
                self.settings.sync()
        except Exception:
            log.exception("could not remember the capture tempo")

    @guarded
    def _flush_capture_tempo(self, *_) -> None:
        try:
            self.settings.sync()
        except Exception:
            log.exception("could not remember the capture tempo")

    @guarded
    def _on_capture_drag(self) -> None:
        sheet = self.capture_sheet
        entry = sheet.entry
        if entry is None or take_is_empty(entry.take):
            return
        try:
            path = self._write_take(entry, sheet.key_spec(), sheet.tempo(), sheet.key_name())
        except Exception as exc:
            log.exception("could not write the take for the drag")
            self.show_error(f"could not write the take: {exc}")
            return
        sheet.drag_tile.start_drag(path)

    def _default_save_name(self, entry: TakeEntry, key_name: str) -> str:
        return f"VoxMIDI take {entry.stamp:%Y-%m-%d %H-%M} ({safe_name(key_name)}).mid"

    @guarded
    def _on_capture_save(self, *_) -> None:
        sheet = self.capture_sheet
        entry = sheet.entry
        if entry is None or take_is_empty(entry.take):
            return
        folder = self.settings.value(SAVE_DIR_KEY, "", type=str)
        if not folder or not Path(folder).is_dir():
            folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation) or ""
        default = str(Path(folder) / self._default_save_name(entry, sheet.key_name()))
        path, _ = QFileDialog.getSaveFileName(self, "Save the take as a MIDI file", default,
                                              "MIDI files (*.mid);;All files (*)")
        if not path:
            return
        if Path(path).suffix.lower() not in (".mid", ".midi"):
            path += ".mid"
        try:
            entry.take.save(path, key=sheet.key_spec(), tempo_bpm=float(sheet.tempo()))
        except Exception as exc:
            log.exception("could not save the take")
            self.show_error(f"could not save the take: {exc}")
            return
        try:
            self.settings.setValue(SAVE_DIR_KEY, str(Path(path).parent))
            self.settings.sync()
        except Exception:
            log.exception("could not remember the save folder")
        self._toast(f"Saved {Path(path).name}")

    @guarded
    def _on_capture_discard(self, *_) -> None:
        entry = self.capture_sheet.entry
        if entry is None:
            self.capture_sheet.hide_sheet()
            return
        if not take_is_empty(entry.take):
            if not self._confirm("Discard take", "Delete this take and its saved file? This cannot be undone."):
                return
        self.discard_take(entry)

    def discard_take(self, entry: TakeEntry) -> None:
        """Forget a take: out of memory, its files in the takes folder deleted, the sheet closed."""
        root = self.capture_takes_dir()
        for f in list(entry.files):
            try:
                if Path(f).parent == root:
                    Path(f).unlink(missing_ok=True)
            except OSError:
                log.exception("could not delete %s", f)
        entry.files.clear()
        entry.path = None
        if entry in self._takes:
            self._takes.remove(entry)
        if self.capture_sheet.entry is entry:
            self.capture_sheet.entry = None
            self.capture_sheet.hide_sheet()
        self._toast("Take discarded")

    # -- recent takes ------------------------------------------------------------------------------

    def _entry_for_file(self, path: Path):
        for e in self._takes:
            if path in e.files:
                return e
        return None

    @guarded
    def _rebuild_recent_menu(self, *_) -> None:
        menu = self.recent_menu
        menu.clear()
        files = self.recent_files()
        held, older = [], []
        for f in files:
            (held if self._entry_for_file(f) is not None else older).append(f)
        if not files:
            a = menu.addAction("No takes yet")
            a.setEnabled(False)
        for f in held:
            e = self._entry_for_file(f)
            notes, _chords, _hits = e.counts
            label = f"{f.stem.replace('VoxMIDI take ', '')}  ·  {fmt_duration(e.take.seconds)}  ·  {_plural(notes, 'note')}"
            act = menu.addAction(label)
            act.setToolTip("Open this take in the panel")
            act.triggered.connect(lambda _=False, e=e: self.open_take(e))
        if older:
            if held:
                menu.addSeparator()
            hdr = menu.addAction("Older takes (files only: click to show in Explorer)")
            hdr.setEnabled(False)
            for f in older:
                act = menu.addAction(f.stem.replace("VoxMIDI take ", ""))
                act.triggered.connect(lambda _=False, f=f: self._reveal(f))
        menu.addSeparator()
        act = menu.addAction("Open the takes folder")
        act.triggered.connect(lambda _=False: self._open_takes_folder())

    def _reveal(self, path) -> None:
        """Show a file in Explorer (selected); other platforms: open its folder."""
        try:
            if sys.platform == "win32":
                subprocess.Popen(["explorer", "/select,", str(path)])
            else:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).parent)))
        except Exception:
            log.exception("could not show %s", path)

    def _open_takes_folder(self) -> None:
        d = self.capture_takes_dir()
        try:
            d.mkdir(parents=True, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))
        except Exception:
            log.exception("could not open the takes folder")

    # -- closing -----------------------------------------------------------------------------------

    def _capture_on_close(self) -> None:
        """Quitting while a take records: finish it and save it, so nothing is lost."""
        try:
            if bool(getattr(self.engine.snapshot(), "capturing", False)):
                self._register_take(self.engine.stop_capture(), open_sheet=False)
        except Exception:
            log.exception("could not keep the take on close")
