"""Motion: the two easing curves (spring and soft), a tiny animated-number helper, the "Reduce motion"
switch and the UI frame-time statistics.

Design rules (see docs/ui-style.md):
  * animate only on interaction or on a real state change, never from the 30 Hz poll;
  * one `MotionValue` per animated property, repainting only the widget that owns it
    (no stylesheet changes per frame);
  * with "Reduce motion" on, or while the widget is not on screen, every animation is a jump.
"""

from __future__ import annotations

import time
from collections import deque

from PyQt6.QtCore import QEasingCurve, QPointF, QVariantAnimation

_REDUCED = False
_LIVE = False           # bounce driven by the live engine data (note-name pop, pad spring): off by default, see below
SETTING_KEY = "reduce_motion"
LIVE_KEY = "live_motion"
FRAME_S = 0.028         # animated widgets repaint at most ~35 times a second


def reduced() -> bool:
    """True when every animation must be an instant change."""
    return _REDUCED


def set_reduced(on: bool) -> None:
    global _REDUCED
    _REDUCED = bool(on)


def live_enabled() -> bool:
    """The animations that the 30 Hz engine data triggers (the wheel's note-name pop and the pad spring) are
    switched off by default: measured on the real Windows platform they added ~2 ms per frame (p95 +4 ms) during a
    busy session, which is more than the budget. Everything the user triggers (switches, sliders, tabs, toasts,
    Start button) stays animated. Settings -> Appearance -> "Bounce on notes and pads" turns them on."""
    return _LIVE and not _REDUCED


def live_choice() -> bool:
    """The user's "Bounce on notes and pads" choice, whatever Reduce motion says."""
    return _LIVE


def set_live(on: bool) -> None:
    global _LIVE
    _LIVE = bool(on)


def _bezier(x1: float, y1: float, x2: float, y2: float) -> QEasingCurve:
    c = QEasingCurve(QEasingCurve.Type.BezierSpline)
    c.addCubicBezierSegment(QPointF(x1, y1), QPointF(x2, y2), QPointF(1.0, 1.0))
    return c


def spring_curve() -> QEasingCurve:
    """Spring: cubic-bezier(.34, 1.56, .64, 1). Overshoots, then settles."""
    return _bezier(0.34, 1.56, 0.64, 1.0)


def soft_curve() -> QEasingCurve:
    """Soft: cubic-bezier(.22, 1, .36, 1). No overshoot."""
    return _bezier(0.22, 1.0, 0.36, 1.0)


SPRING = spring_curve()
SOFT = soft_curve()


class MotionValue:
    """A float that eases towards a target.

    `on_change(value)` is called on every step (the owner stores nothing: it reads `.value`
    and calls `update()` on itself). `animate(target)` is a no-op when the value is already
    heading for (or sitting on) that target, so a 30 Hz poll that keeps asking for the same
    state never restarts anything. `starts` counts real animation starts, for tests.
    """

    def __init__(self, owner, value: float = 0.0, on_change=None):
        self._value = float(value)
        self._target = float(value)
        self._on_change = on_change
        self._owner = owner
        self.starts = 0
        self._anim: QVariantAnimation | None = None
        self._last_paint = 0.0

    @property
    def value(self) -> float:
        return self._value

    @property
    def target(self) -> float:
        return self._target

    @property
    def running(self) -> bool:
        return self._anim is not None and self._anim.state() == QVariantAnimation.State.Running

    def _stop(self) -> None:
        if self._anim is not None:
            self._anim.stop()

    def set(self, value: float) -> None:
        """Jump (no animation)."""
        self._stop()
        self._value = self._target = float(value)
        self._notify()

    def animate(self, target: float, ms: int = 500, curve: QEasingCurve | None = None,
                start: float | None = None) -> None:
        target = float(target)
        if start is None and target == self._target:
            return                                   # unchanged state: nothing to (re)start
        visible = getattr(self._owner, "isVisible", None)
        if _REDUCED or ms <= 0 or (visible is not None and not visible()):
            self.set(target)
            return
        if start is not None:
            self._value = float(start)
        self._target = target
        self.starts += 1
        if self._anim is None:
            self._anim = QVariantAnimation(self._owner)
            self._anim.valueChanged.connect(self._step)
            self._anim.finished.connect(self._done)
        else:
            self._anim.stop()
        a = self._anim
        a.setDuration(int(ms))
        a.setEasingCurve(curve if curve is not None else SPRING)
        a.setStartValue(self._value)
        a.setEndValue(target)
        a.start()

    def _step(self, v) -> None:
        self._value = float(v)
        t = time.perf_counter()
        if t - self._last_paint < FRAME_S and abs(self._value - self._target) > 1e-4:
            return                          # Qt ticks animations at ~60 Hz; 30 fps is plenty for a 0.4 s spring
        self._last_paint = t
        self._notify()

    def _done(self) -> None:
        """The animation ran to its end: land exactly on the target and tell the owner once more (a Qt animation
        whose start equals its end emits no value at all)."""
        self._value = self._target
        self._notify()

    def _notify(self) -> None:
        if self._on_change is not None:
            self._on_change(self._value)


class Loop:
    """A repeating 0..1 phase (status-dot beat, Start-button ring). Runs only while `active`."""

    MIN_STEP = 0.012

    def __init__(self, owner, period_ms: int, on_change, curve: QEasingCurve | None = None):
        self.phase = 0.0
        self._on_change = on_change
        self._anim = QVariantAnimation(owner)
        self._anim.setDuration(int(period_ms))
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.setLoopCount(-1)
        if curve is not None:
            self._anim.setEasingCurve(curve)
        self._anim.valueChanged.connect(self._step)

    @property
    def active(self) -> bool:
        return self._anim.state() == QVariantAnimation.State.Running

    def set_active(self, on: bool) -> None:
        on = bool(on) and not _REDUCED
        if on and not self.active:
            self._anim.start()
        elif not on and self.active:
            self._anim.stop()
            self.phase = 0.0
            self._on_change(0.0)

    def _step(self, v) -> None:
        ph = float(v)
        if abs(ph - self.phase) < self.MIN_STEP and ph > self.phase:
            return                          # the Qt animation timer ticks at ~60 Hz; a slow loop repaints at ~30
        self.phase = ph
        self._on_change(self.phase)


# -------------------------------------------------------------------------------- frame statistics

class FrameStats:
    """Rolling UI-thread cost: the 30 Hz poll slot and the (guarded) paint events that follow it.

    One "frame" is a poll plus every custom paint recorded before the next poll. Cheap enough to
    leave on: two perf_counter reads per poll and per custom paint.
    """

    def __init__(self, size: int = 300):
        self.poll_ms: deque = deque(maxlen=size)
        self.frame_ms: deque = deque(maxlen=size)
        self._paint_acc = 0.0
        self._last_poll = 0.0

    def add_paint(self, seconds: float) -> None:
        self._paint_acc += seconds

    def add_poll(self, seconds: float) -> None:
        # paints that happened since the previous poll belong to the previous frame
        if self.poll_ms:
            self.frame_ms.append(self._last_poll + self._paint_acc * 1000.0)
        self._paint_acc = 0.0
        self._last_poll = seconds * 1000.0
        self.poll_ms.append(self._last_poll)

    def reset(self) -> None:
        self.poll_ms.clear()
        self.frame_ms.clear()
        self._paint_acc = 0.0

    @staticmethod
    def _stats(vals) -> dict:
        v = sorted(vals)
        if not v:
            return {"n": 0, "median": 0.0, "p95": 0.0, "max": 0.0}
        return {"n": len(v), "median": v[len(v) // 2], "p95": v[min(len(v) - 1, int(len(v) * 0.95))],
                "max": v[-1]}

    def summary(self) -> dict:
        return {"poll": self._stats(self.poll_ms), "frame": self._stats(self.frame_ms)}


STATS = FrameStats()
now = time.perf_counter
