"""k-nearest-neighbour trigger classifier with rejection and a confusion check.

With at most 12 takes per trigger and 8 triggers, kNN on z-scored features is
as good as anything heavier, trains instantly and is easy to reason about.

Rejection: a hit further from every trained take than `reject_factor` times
the typical take-to-take distance of the winning trigger is not fired - so a
sung syllable or a cough does not fire the nearest drum.

Confusion: leave-one-out classification of the training takes; a pair of
triggers whose takes get mistaken for each other more than CONFUSION_WARN of
the time is reported, so the UI can warn that they sound too alike.
"""

from __future__ import annotations

import numpy as np

CONFUSION_WARN = 0.15
STD_FLOOR = 0.05


class TriggerModel:
    def __init__(self, k: int = 3, reject_factor: float = 3.0):
        self.k = k
        self.reject_factor = reject_factor
        self.labels: list = []
        self._X = np.zeros((0, 0), dtype=np.float32)
        self._y = np.zeros(0, dtype=np.int64)
        self._mean = None
        self._std = None
        self._scale: dict[int, float] = {}

    @property
    def ready(self) -> bool:
        return self._X.shape[0] > 0

    def fit(self, samples: dict) -> None:
        """samples: {label: [feature vectors]}. Labels with no samples are ignored."""
        self.labels = [lab for lab, xs in samples.items() if len(xs)]
        if not self.labels:
            self._X = np.zeros((0, 0), dtype=np.float32)
            return
        X = np.concatenate([np.asarray(samples[lab], dtype=np.float32).reshape(len(samples[lab]), -1)
                            for lab in self.labels])
        y = np.concatenate([np.full(len(samples[lab]), i) for i, lab in enumerate(self.labels)])
        self._mean = X.mean(axis=0)
        self._std = np.maximum(X.std(axis=0), STD_FLOOR)
        self._X = (X - self._mean) / self._std
        self._y = y
        # typical distance from a take to its nearest other take of the same trigger
        d = self._pairwise(self._X)
        np.fill_diagonal(d, np.inf)
        self._scale = {}
        for i in range(len(self.labels)):
            idx = np.flatnonzero(y == i)
            if idx.size >= 2:
                nn = d[np.ix_(idx, idx)].min(axis=1)
                self._scale[i] = float(np.median(nn))
        overall = np.median(list(self._scale.values())) if self._scale else 1.0
        for i in range(len(self.labels)):
            self._scale.setdefault(i, float(overall) if overall > 0 else 1.0)

    @staticmethod
    def _pairwise(A: np.ndarray, B: np.ndarray | None = None) -> np.ndarray:
        B = A if B is None else B
        d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
        return np.sqrt(np.maximum(d2, 0.0))

    def _vote(self, d: np.ndarray, exclude: int | None = None):
        order = np.argsort(d)
        if exclude is not None:
            order = order[order != exclude]
        k = min(self.k, order.size)
        votes = np.zeros(len(self.labels))
        for j in order[:k]:
            votes[self._y[j]] += 1.0 / (d[j] + 1e-6)
        win = int(np.argmax(votes))
        nearest_same = min(d[j] for j in order if self._y[j] == win)
        return win, float(nearest_same)

    def predict(self, x: np.ndarray):
        """Returns (label or None if rejected, distance, relative distance)."""
        if not self.ready:
            return None, np.inf, np.inf
        z = (np.asarray(x, dtype=np.float32) - self._mean) / self._std
        d = np.sqrt(((self._X - z) ** 2).sum(axis=1))
        win, dist = self._vote(d)
        rel = dist / max(self._scale[win], 1e-6)
        if self.reject_factor > 0 and rel > self.reject_factor:
            return None, dist, rel
        return self.labels[win], dist, rel

    def confusion(self):
        """Leave-one-out confusion. Returns (matrix rows=true cols=predicted, warnings).
        warnings: [(label_a, label_b, rate)] for pairs above CONFUSION_WARN."""
        n = len(self.labels)
        M = np.zeros((n, n))
        if not self.ready or n < 2:
            return M, []
        D = self._pairwise(self._X)
        for i in range(self._X.shape[0]):
            win, _ = self._vote(D[i], exclude=i)
            M[self._y[i], win] += 1
        rows = M / np.maximum(M.sum(axis=1, keepdims=True), 1)
        warn = []
        for a in range(n):
            for b in range(a + 1, n):
                rate = max(rows[a, b], rows[b, a])
                if rate > CONFUSION_WARN:
                    warn.append((self.labels[a], self.labels[b], float(rate)))
        return rows, warn
