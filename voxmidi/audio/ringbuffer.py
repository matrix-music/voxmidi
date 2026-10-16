"""Single-producer / single-consumer float ring buffer.

The audio callback is the only writer and the analysis thread the only
reader. Each side only ever stores its own counter, and a Python int store is
atomic under the GIL, so no lock is needed. Counters grow forever (never
wrap) which makes "how much is available" and "did we overrun" trivial.
"""

from __future__ import annotations

import numpy as np


class RingBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self._data = np.zeros(capacity, dtype=np.float32)
        self._w = 0  # written by producer only
        self._r = 0  # written by consumer only
        self.overruns = 0  # samples the reader lost (written by consumer)

    def write(self, x: np.ndarray) -> None:
        n = x.shape[0]
        if n > self.capacity:
            x = x[-self.capacity:]
            n = self.capacity
        start = self._w % self.capacity
        first = min(n, self.capacity - start)
        self._data[start:start + first] = x[:first]
        if first < n:
            self._data[:n - first] = x[first:]
        self._w += n  # publish only after the data is in place

    def available(self) -> int:
        return self._w - self._r

    @property
    def write_count(self) -> int:
        return self._w

    @property
    def read_count(self) -> int:
        return self._r

    def read(self, n: int, out: np.ndarray) -> bool:
        """Copy the next n samples into out[:n]. False if fewer are available."""
        w = self._w
        if w - self._r > self.capacity // 2:
            # Reader fell half a buffer behind (and the writer may be about to
            # overwrite what it would copy): drop the backlog, keep the newest hop.
            new_r = w - n
            self.overruns += new_r - self._r
            self._r = new_r
        if w - self._r < n:
            return False
        start = self._r % self.capacity
        first = min(n, self.capacity - start)
        out[:first] = self._data[start:start + first]
        if first < n:
            out[first:n] = self._data[:n - first]
        self._r += n
        return True
