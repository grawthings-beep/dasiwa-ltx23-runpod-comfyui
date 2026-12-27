"""Measure recurrent motion on signed, spatially pooled flow at the WAN frame rate."""
from dataclasses import dataclass

import cv2
import numpy as np


def vectors(edges):
    # Pool cells separately: a left-moving sleeve must not cancel a right-moving one.
    return np.stack([cv2.resize(flow, (4, 5), interpolation=cv2.INTER_AREA).ravel()
                     for flow, _ in edges])


def _cos(a, b):
    return float((a * b).sum() / max(1e-8, np.linalg.norm(a) * np.linalg.norm(b)))


def _measure(v):
    speed = np.linalg.norm(v, axis=1).mean()
    # Integrate one cycle, removing translation. Total distance alone also
    # rewards rapid jitter with no real excursion.
    path = np.cumsum(v - v.mean(axis=0), axis=0)
    amplitude = np.linalg.norm(np.ptp(path, axis=0))
    return np.array([speed, amplitude])


@dataclass
class Rhythm:
    period: int
    confidence: float
    typical: np.ndarray
    jerk_limit: float

    def windows(self, motion):
        p = self.period
        center = len(motion) // 2
        # Check both sides as well as the wrap, so one quiet half isn't
        # hidden by a single large jump on the opposite side.
        samples = [_measure(motion[i:i+p]) for i in
                   (center-p, center-p//2, center)]
        return np.asarray(samples) / self.typical

    def accepts(self, motion):
        ratios = self.windows(motion)
        if (ratios < (.62, .60)).any() or (ratios > (1.55, 1.60)).any():
            return False
        p = self.period
        mid = len(motion) // 2
        before, after = motion[mid-p:mid], motion[mid:mid+p]
        return _cos(before, after) >= max(.18, self.confidence * .35)


def detect(motion, changes):
    """Use only the untouched middle. Require three repeats and a reversal."""
    n = len(motion)
    if n < 12 or np.sqrt(np.mean(motion ** 2)) < .055:
        return None
    sim = [1.] + [_cos(motion[k:], motion[:-k]) for k in range(1, min(14, n // 3 + 2))]
    peaks = [k for k in range(4, len(sim)-1) if sim[k] >= .60
             and sim[k-1] < sim[k] >= sim[k+1] and min(sim[1:k]) < -.15]
    if not peaks:
        return None
    # Prefer the fundamental to a slightly stronger harmonic.
    best = max(sim[k] for k in peaks)
    p = next(k for k in peaks if sim[k] >= best - .12)
    half = (n-p) // 2
    if min(_cos(motion[i:j], motion[i+p:j+p])
           for i, j in ((0, half), (half, n-p))) < .42:
        return None
    windows = np.stack([_measure(motion[i:i+p]) for i in range(n-p+1)])
    typical = np.median(windows, axis=0)
    if min(typical) < .12 or np.mean(np.min(windows / typical, axis=1) < .55) > .20:
        return None
    return Rhythm(p, sim[p], typical, float(np.percentile(changes, 95)))
