"""`guarded`: one bad paint / timer / slot must never abort the process.

PyQt aborts the whole process when a Python exception escapes a slot or a paint event, so every Qt entry point
of the UI is wrapped. Each distinct error is logged with a traceback once; repeats are silent so a 30 Hz timer
cannot flood the log. Custom paint events are also timed (motion.STATS) for the UI cost readout.
"""

from __future__ import annotations

import functools
import logging

from .motion import STATS as _STATS, now as _now

log = logging.getLogger(__name__)

_seen_errors: set[str] = set()
PAINT_HOOK = None        # a profiling aid: when set, called as PAINT_HOOK(qualified paintEvent name, seconds)


def guarded(fn):
    paint = fn.__name__ == "paintEvent"

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = _now() if paint else 0.0
        try:
            return fn(*args, **kwargs)
        except Exception:
            key = f"{fn.__qualname__}"
            if key not in _seen_errors:
                _seen_errors.add(key)
                log.exception("unhandled error in %s", fn.__qualname__)
            return None
        finally:
            if paint:
                dt = _now() - t0
                _STATS.add_paint(dt)
                hook = PAINT_HOOK
                if hook is not None:
                    hook(fn.__qualname__, dt)
    return wrapper
