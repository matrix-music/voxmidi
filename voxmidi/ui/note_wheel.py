"""NoteWheel: 12 pitch-class segments, the sounding note and a beam that shows the intonation.

Pure painting widget. It knows nothing about the engine; the window feeds it through `set_key_mask`,
`set_muted`, `set_chord_pcs` and `set_state`.

The look (docs/ui-style.md): a recessed ring; in-key notes are raised segments with their letters, out-of-key
notes are dim, recessed and unlabelled. The sounding note fills its segment in the primary colour and a soft
beam (a wedge that fades towards the centre) points at the RAW pitch, so it leans off the segment centre when
you are sharp or flat: the segment edge is 50 cents. Chord tones get a thin tertiary outline. The centre shows
the note name with its octave, then the frequency and the cents offset.
"""

from __future__ import annotations

import logging
import math

import numpy as np
from PyQt6.QtCore import QPointF, QRect, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QRegion
from PyQt6.QtWidgets import QSizePolicy, QWidget

from ..dsp.notes import NOTE_NAMES, note_name
from . import theme
from .guard import guarded  # noqa: F401  (re-exported: the other UI modules import it from here)
from .motion import SPRING, MotionValue, live_enabled as _live_enabled
from .theme import fill_panel, opaque_on_panel, qcolor

log = logging.getLogger(__name__)

SEG_GAP_DEG = 2.6          # the gap between two segments, in degrees (at the ring's mid radius)
BEAM_HALF_DEG = 6.5        # half width of the beam at the rim


class NoteWheel(QWidget):
    pcClicked = pyqtSignal(int)  # pitch class 0-11 of the clicked segment

    def __init__(self, parent=None):
        super().__init__(parent)
        self._mask = np.ones(12, dtype=bool)
        self._muted: frozenset[int] = frozenset()
        self._chord_pcs: frozenset[int] = frozenset()
        self._bend = 0.0  # semitones currently being sent
        self._note: int | None = None
        self._cents = 0.0
        self._f0 = 0.0
        self._raw_midi: float | None = None
        self._sig: tuple = ()
        self._layer: QPixmap | None = None
        self._layer_key: tuple = ()
        self._paths: dict = {}              # sector paths per (pitch class, inset), valid for one geometry
        self._paths_key: tuple = ()
        self._fonts: dict = {}              # fonts per (role, pixel size)
        # note-name pop (scale .35 -> 1): each animation frame repaints only the middle of the wheel
        self._pop = MotionValue(self, 1.0, lambda _v: self._update_centre())
        opaque_on_panel(self)
        self.setMinimumSize(240, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    # -- plain setter API -----------------------------------------------------

    def set_key_mask(self, mask) -> None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != (12,):
            raise ValueError("key mask needs 12 booleans")
        self._mask = m.copy()
        self.update()

    def set_muted(self, pcs) -> None:
        self._muted = frozenset(int(p) % 12 for p in pcs)
        self.update()

    def set_chord_pcs(self, pcs) -> None:
        """Pitch classes of the chord sounding now (thin tertiary outline on their segments)."""
        new = frozenset(int(p) % 12 for p in (pcs or ()))
        if new != self._chord_pcs:
            self._chord_pcs = new
            self.update()

    def set_bend(self, semitones: float) -> None:
        """Bend currently being sent (0 hides the indicator)."""
        b = float(semitones)
        if abs(b - self._bend) > 1e-3:
            self._bend = b
            self.update()

    def set_state(self, note: int | None, cents: float, f0: float, raw_midi: float | None) -> None:
        changed_note = note != self._note
        self._note = note
        cents, f0 = float(cents), float(f0)
        self._cents = cents if math.isfinite(cents) else 0.0           # NaN / inf from a broken state never reach paint
        self._f0 = f0 if math.isfinite(f0) else 0.0
        if raw_midi is not None and not math.isfinite(float(raw_midi)):
            raw_midi = None
        self._raw_midi = raw_midi
        if changed_note and note is not None and _live_enabled() and not self._pop.running:
            # only when the note really changes (never per poll), and not again while the last pop still plays:
            # a fast run of notes would otherwise keep the name flickering
            self._pop.animate(1.0, 450, SPRING, start=0.4)
        # an unchanged poll costs no repaint: the beam moves at 1 cent steps, the frequency at 1 Hz
        sig = (note, round(self._cents), round(self._f0), raw_midi is None)
        if sig != self._sig:
            self._sig = sig
            self.update()

    def sizeHint(self):
        return QSize(380, 380)

    def _centre_rect(self) -> QRect:
        """Bounding square of the disc inside the ring, where the note name pops."""
        cx, cy, _r_out, r_in = self._geometry()
        r = r_in * 0.97
        return QRectF(cx - r, cy - r, 2 * r, 2 * r).toAlignedRect()

    def _update_centre(self) -> None:
        self.update(QRegion(self._centre_rect(), QRegion.RegionType.Ellipse))

    def _geometry(self) -> tuple[float, float, float, float]:
        """(cx, cy, r_out, r_in) of the segment ring."""
        w, h = self.width(), self.height()
        r_out = min(w, h) / 2.0 - 5.0
        return w / 2.0, h / 2.0, r_out, r_out * 0.66

    def pc_at(self, x: float, y: float) -> int | None:
        """Pitch class of the ring segment under (x, y), or None."""
        cx, cy, r_out, r_in = self._geometry()
        if r_out < 20:
            return None
        dx, dy = x - cx, cy - y
        r = math.hypot(dx, dy)
        if r < r_in or r > r_out:
            return None
        deg = math.degrees(math.atan2(dx, dy)) % 360.0  # clockwise from straight up
        return int((deg + 15.0) // 30.0) % 12

    def pc_centre(self, pc: int) -> QPointF:
        """Centre of a segment (for tests and hit-testing)."""
        cx, cy, r_out, r_in = self._geometry()
        a = math.radians(90.0 - 30.0 * pc)
        mid = (r_out + r_in) / 2.0
        return QPointF(cx + mid * math.cos(a), cy - mid * math.sin(a))

    def mousePressEvent(self, event) -> None:
        try:
            if event.button() == Qt.MouseButton.LeftButton:
                pos = event.position()
                pc = self.pc_at(pos.x(), pos.y())
                if pc is not None:
                    self.pcClicked.emit(pc)
        except Exception:
            log.exception("wheel click failed")

    # -- painting -------------------------------------------------------------

    @staticmethod
    def _sector(cx: float, cy: float, r_out: float, r_in: float, centre_deg: float, half_deg: float) -> QPainterPath:
        """The ring sector around `centre_deg` (Qt angle: counter-clockwise from 3 o'clock)."""
        outer = QRectF(cx - r_out, cy - r_out, 2 * r_out, 2 * r_out)
        inner = QRectF(cx - r_in, cy - r_in, 2 * r_in, 2 * r_in)
        start, sweep = centre_deg + half_deg, -2.0 * half_deg
        path = QPainterPath()
        path.arcMoveTo(outer, start)
        path.arcTo(outer, start, sweep)
        path.arcTo(inner, start + sweep, -sweep)
        path.closeSubpath()
        return path

    def _seg_path(self, pc: int, geo, inset: float = 0.0) -> QPainterPath:
        """The sector of one segment. Cached: the 30 Hz paint asks for the same two or three paths every time."""
        if geo != self._paths_key:
            self._paths, self._paths_key = {}, geo
        key = (pc, inset)
        path = self._paths.get(key)
        if path is None:
            cx, cy, r_out, r_in = geo
            half = 15.0 - SEG_GAP_DEG / 2.0
            path = self._paths[key] = self._sector(cx, cy, r_out - 2.0 - inset, r_in + 2.0 + inset,
                                                   90.0 - 30.0 * pc, half - inset * 0.6)
        return path

    def _font_for(self, role: str, px: int, weight: QFont.Weight) -> QFont:
        key = (role, px, int(weight.value) if hasattr(weight, "value") else int(weight))
        f = self._fonts.get(key)
        if f is None:
            f = QFont(self.font())
            f.setPixelSize(px)
            f.setWeight(weight)
            if len(self._fonts) > 24:
                self._fonts.clear()
            self._fonts[key] = f
        return f

    def _label_font(self, r_out: float) -> QFont:
        return self._font_for("label", max(10, int(r_out * 0.085)), QFont.Weight.DemiBold)

    def _label_pos(self, pc: int, geo) -> QPointF:
        cx, cy, r_out, r_in = geo
        a = math.radians(90.0 - 30.0 * pc)
        mid = (r_out + r_in) / 2.0
        return QPointF(cx + mid * math.cos(a), cy - mid * math.sin(a))

    def _draw_static_segment(self, p: QPainter, pc: int, geo, font: QFont) -> None:
        in_key = bool(self._mask[pc])
        muted = pc in self._muted
        path = self._seg_path(pc, geo)
        p.setBrush(Qt.BrushStyle.NoBrush)
        if in_key and not muted:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor("shadow"))
            p.save()
            p.translate(0, 1.6)
            p.drawPath(path)
            p.restore()
            grad = QLinearGradient(0, geo[1] - geo[2], 0, geo[1] + geo[2])
            raised = qcolor("raised")
            grad.setColorAt(0.0, raised.lighter(110) if theme.current() == "Dark" else raised)
            grad.setColorAt(1.0, raised.darker(106))
            p.setBrush(grad)
            p.setPen(QPen(qcolor("line"), 0.8))
            p.drawPath(path)
        else:                                          # recessed: out of key, or muted
            rec = qcolor("recess")
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(rec.darker(118) if theme.current() == "Dark" else rec.darker(106))
            p.drawPath(path)
        if in_key:
            p.setFont(font)
            t = self._label_pos(pc, geo)
            p.setPen(qcolor("faint") if muted else qcolor("text"))
            p.drawText(QRectF(t.x() - 24, t.y() - 12, 48, 24), int(Qt.AlignmentFlag.AlignCenter), NOTE_NAMES[pc])
        if muted:   # a red X: clearly "off", unlike the dimmed out-of-key look
            t = self._label_pos(pc, geo)
            m = max(5.0, geo[2] * 0.04)
            p.setPen(QPen(qcolor("bad"), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(t.x() - m, t.y() - m), QPointF(t.x() + m, t.y() + m))
            p.drawLine(QPointF(t.x() - m, t.y() + m), QPointF(t.x() + m, t.y() - m))

    def _static_layer(self, geo) -> QPixmap:
        """The recessed ring and the 12 segments, drawn once and re-used until the key, the mutes, the size or
        the theme change. The 30 Hz poll then only blits it and draws the sounding note, the beam and the name."""
        dpr = self.devicePixelRatioF()
        key = (self.width(), self.height(), dpr, theme.version(), self._mask.tobytes(), self._muted)
        if self._layer is not None and self._layer_key == key:
            return self._layer
        pix = QPixmap(int(self.width() * dpr), int(self.height() * dpr))
        pix.setDevicePixelRatio(dpr)
        pix.fill(qcolor("panel"))
        q = QPainter(pix)
        try:
            q.setRenderHint(QPainter.RenderHint.Antialiasing)
            q.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            cx, cy, r_out, r_in = geo
            ring = QPainterPath()
            ring.addEllipse(QPointF(cx, cy), r_out + 1.0, r_out + 1.0)
            ring.addEllipse(QPointF(cx, cy), r_in - 1.0, r_in - 1.0)
            q.setPen(Qt.PenStyle.NoPen)
            q.setBrush(qcolor("recess"))
            q.drawPath(ring)
            # the dial inside the ring, a touch lighter than the panel so the centre reads as one thing
            q.setBrush(qcolor("recess").darker(104) if theme.current() == "Dark" else qcolor("panel"))
            q.drawEllipse(QPointF(cx, cy), r_in - 6.0, r_in - 6.0)
            font = self._label_font(r_out)
            for pc in range(12):
                self._draw_static_segment(q, pc, geo, font)
        finally:
            q.end()
        self._layer, self._layer_key = pix, key
        return pix

    def _note_angle(self) -> float | None:
        """Where the beam points: the sounding note's angle plus the cents offset (clockwise degrees from the top)."""
        if self._note is not None:
            off = max(-100.0, min(100.0, self._cents)) / 100.0 * 30.0
            return (self._note % 12) * 30.0 + off
        if self._raw_midi is not None:
            return (self._raw_midi % 12.0) * 30.0
        return None

    @guarded
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            geo = self._geometry()
            cx, cy, r_out, r_in = geo
            if r_out < 20:
                fill_panel(p, event)
                return
            p.drawPixmap(0, 0, self._static_layer(geo))       # (opaque: the panel colour is part of it)
            pop_frame = event.rect() == self._centre_rect()   # only the disc inside the ring changed: skip the ring
            if not pop_frame:
                self._paint_chord_outlines(p, geo)
                if self._note is not None:                    # the sounding segment on top of the cached ring
                    self._paint_active(p, geo)
                self._paint_beam(p, geo)
                if self._note is not None:
                    self._paint_active_label(p, geo)
            self._paint_centre(p, cx, cy, r_in)
        finally:
            p.end()

    def _paint_chord_outlines(self, p: QPainter, geo) -> None:
        if not self._chord_pcs:
            return
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(qcolor("tertiary"), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                      Qt.PenJoinStyle.RoundJoin))
        for pc in self._chord_pcs:
            p.drawPath(self._seg_path(pc, geo, inset=1.8))

    def _paint_active(self, p: QPainter, geo) -> None:
        pc = self._note % 12
        path = self._seg_path(pc, geo)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(qcolor("primary"))
        p.drawPath(path)
        if pc in self._chord_pcs:                         # a sounding note that is also a chord tone
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(qcolor("tertiary"), 2.2))
            p.drawPath(self._seg_path(pc, geo, inset=1.8))

    def _paint_active_label(self, p: QPainter, geo) -> None:
        """The letter of the sounding segment, on top of the beam."""
        pc = self._note % 12
        p.setFont(self._label_font(geo[2]))
        t = self._label_pos(pc, geo)
        p.setPen(qcolor("on_primary"))
        p.drawText(QRectF(t.x() - 24, t.y() - 12, 48, 24), int(Qt.AlignmentFlag.AlignCenter), NOTE_NAMES[pc])

    def _paint_beam(self, p: QPainter, geo) -> None:
        ang = self._note_angle()
        if ang is None:
            return
        cx, cy, r_out, r_in = geo
        a = math.radians(90.0 - ang)                       # standard math angle, y up
        ux, uy = math.cos(a), -math.sin(a)                 # screen direction of the beam
        nx, ny = -uy, ux
        rim = r_out - 3.0
        half = rim * math.tan(math.radians(BEAM_HALF_DEG))
        tip = QPointF(cx + ux * rim, cy + uy * rim)
        wedge = QPainterPath(QPointF(cx, cy))
        wedge.lineTo(QPointF(tip.x() + nx * half, tip.y() + ny * half))
        wedge.lineTo(QPointF(tip.x() - nx * half, tip.y() - ny * half))
        wedge.closeSubpath()
        col = qcolor("primary")
        grad = QLinearGradient(QPointF(cx, cy), tip)
        c0, c1, c2 = QColor(col), QColor(col), QColor(col)
        c0.setAlphaF(0.0)
        c1.setAlphaF(0.30)
        c2.setAlphaF(0.85)
        grad.setColorAt(0.0, c0)
        grad.setColorAt(0.5, c1)
        grad.setColorAt(1.0, c2)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawPath(wedge)
        if self._note is not None:
            # over the filled segment the beam must stay visible: its ring part again, in the on-primary colour
            # (a trapezoid from the inner to the outer edge of the ring: no clip path needed)
            r0 = r_in + 2.0
            h0 = half * r0 / rim
            oc = qcolor("on_primary")
            oc.setAlphaF(0.55)
            z = QColor(oc)
            z.setAlphaF(0.0)
            g2 = QLinearGradient(QPointF(cx + ux * r0, cy + uy * r0), tip)
            g2.setColorAt(0.0, z)
            g2.setColorAt(0.3, z)
            g2.setColorAt(1.0, oc)
            trap = QPolygonF([QPointF(cx + ux * r0 + nx * h0, cy + uy * r0 + ny * h0),
                              QPointF(tip.x() + nx * half, tip.y() + ny * half),
                              QPointF(tip.x() - nx * half, tip.y() - ny * half),
                              QPointF(cx + ux * r0 - nx * h0, cy + uy * r0 - ny * h0)])
            p.setBrush(g2)
            p.drawPolygon(trap)

    def _paint_centre(self, p: QPainter, cx: float, cy: float, r_in: float) -> None:
        p.setFont(self._font_for("big", max(16, int(r_in * 0.5)), QFont.Weight.Bold))
        p.setPen(qcolor("primary_text") if self._note is not None else qcolor("faint"))
        text = note_name(self._note) if self._note is not None else "—"
        name_rect = QRectF(cx - r_in, cy - r_in * 0.46, 2 * r_in, r_in * 0.66)
        k = self._pop.value
        if k != 1.0:                         # spring pop of the note name when the note changes
            p.save()
            c = name_rect.center()
            p.translate(c)
            p.scale(k, k)
            p.translate(-c)
            p.setOpacity(max(0.0, min(1.0, k * 1.6)))
            p.drawText(name_rect, int(Qt.AlignmentFlag.AlignCenter), text)
            p.restore()
        else:
            p.drawText(name_rect, int(Qt.AlignmentFlag.AlignCenter), text)

        p.setFont(self._font_for("small", max(11, int(r_in * 0.16)), QFont.Weight.DemiBold))
        p.setPen(qcolor("muted"))
        if self._note is not None and self._f0 > 0.0:
            info = f"{self._f0:.0f} Hz   {self._cents:+.0f} c"
        else:
            info = ""
        p.drawText(QRectF(cx - r_in, cy + r_in * 0.22, 2 * r_in, r_in * 0.26),
                   int(Qt.AlignmentFlag.AlignCenter), info)

        if abs(self._bend) > 0.05:  # pitch-bend indicator: arrow + semitones
            p.setPen(qcolor("primary_text"))
            arrow = "▲" if self._bend > 0 else "▼"
            p.drawText(QRectF(cx - r_in, cy + r_in * 0.48, 2 * r_in, r_in * 0.24),
                       int(Qt.AlignmentFlag.AlignCenter), f"bend {arrow} {abs(self._bend):.1f} st")
