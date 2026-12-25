"""Place rectified sidewall stills using their measured overlaps.

Coordinates are unwrapped until a still ties together two ends of the
observed arc. Tile visibility and tube identity belong to the caller.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .models import Image


@dataclass
class _Angle:
    signal: np.ndarray
    padded: np.ndarray
    energy: np.ndarray
    sharpness: float
    x: float = 0.
    y: float = 0.


def _describe(band: Image, size: tuple[int, int]) -> _Angle:
    """Horizontal ink gradients and energy for every possible overlap."""
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    signal = cv2.Sobel(cv2.GaussianBlur(small, (3, 3), .7), cv2.CV_32F, 1, 0)
    np.clip(signal, -160., 160., out=signal)
    h, w = signal.shape
    # Retain at least a quarter-band (30 degrees) of shared surface. A
    # vertical shift can span both directions of the allowed camera jitter.
    mx, my = round(.75*w), round(.13*h)
    padded = cv2.copyMakeBorder(signal, my, my, mx, mx, cv2.BORDER_CONSTANT)
    dx = np.arange(-mx, mx+1)
    dy = np.arange(-my, my+1)[:, None]
    x0, x1 = np.maximum(dx, 0), np.minimum(dx, 0) + w
    y0, y1 = np.maximum(dy, 0), np.minimum(dy, 0) + h
    integral = cv2.integral(signal * signal, sdepth=cv2.CV_64F)
    energy = (integral[y1, x1] + integral[y0, x0]
              - integral[y1, x0] - integral[y0, x1])
    # Very weak texture cannot establish a shift even if the ratio of the
    # dot product to the two norms would be high.
    norm = np.sqrt(np.maximum(energy, 8.**2 * (x1-x0) * (y1-y0)))
    return _Angle(signal, padded, norm.astype(np.float32), float(signal.std()))


def _spread(a: np.ndarray, b: np.ndarray) -> bool:
    """Require agreement in separate regions of the actual shared pixels."""
    def grid(pixels):
        return cv2.resize(pixels, (3, 3), interpolation=cv2.INTER_AREA)

    aa, bb = grid(a*a), grid(b*b)
    agree = (aa > 64) & (bb > 64) & (grid(a*b) > .42 * np.sqrt(aa*bb))
    return agree.any(axis=0).sum() >= 2 and agree.any(axis=1).sum() >= 2


def _match(ref: _Angle, new: _Angle) -> tuple[float, float, float] | None:
    """Find a unique signed translation, normalizing only the shared area."""
    scores = cv2.matchTemplate(ref.padded, new.signal, cv2.TM_CCORR)
    # A positive displacement in the reference is negative in the query.
    scores /= ref.energy * new.energy[::-1, ::-1]
    _, peak, _, (u, v) = cv2.minMaxLoc(scores)
    if peak < .50:
        return None
    h, w = new.signal.shape
    dx, dy = u - scores.shape[1]//2, v - scores.shape[0]//2
    # Reject competing offsets, including periodic bar patterns.
    radius = max(2, round(.035*w))
    if (scores[:, :max(0, u-radius)].max(initial=-1) > peak - .08 or
            scores[:, u+radius+1:].max(initial=-1) > peak - .08):
        return None
    ref_crop = ref.signal[max(0, dy):h+min(0, dy), max(0, dx):w+min(0, dx)]
    new_crop = new.signal[max(0, -dy):h-max(0, dy), max(0, -dx):w-max(0, dx)]
    if not _spread(ref_crop, new_crop):
        return None

    def refine(row, i):
        if not 0 < i < len(row)-1:
            return 0.
        a, b, c = map(float, row[i-1:i+2])
        curvature = 2*b - a - c
        return .5 * (c-a) / curvature if curvature > 1e-6 else 0.

    return peak, dx + refine(scores[v], u), dy + refine(scores[:, u], v)


class StillAngles:
    """Match a front 120° band to a bounded bank of independently placed views."""

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self._size = min(width//3, 144), min(height, 360)
        self._bank: dict[int, _Angle] = {}
        self.seam = False

    def register(self, band: Image) -> tuple[float, float] | None:
        """Return the center in original panorama pixels, relative to the first still."""
        if band.shape != (self.height, self.width//3, 3) or band.dtype != np.uint8:
            raise ValueError("Expected a BGR uint8 band spanning one third of the panorama.")
        new = _describe(band, self._size)
        if new.sharpness < 8:
            return None
        if not self._bank:
            if _match(new, new) is None:
                return None
            self._bank[0] = new
            return 0., 0.

        sx, sy = band.shape[1] / self._size[0], self.height / self._size[1]
        votes = []
        for ref in self._bank.values():
            match = _match(ref, new)
            if match is None:
                continue
            score, dx, dy = match
            x, y = ref.x + dx*sx, ref.y + dy*sy
            if abs(y) <= .065*self.height:
                votes.append((score, x, y))
        if not votes:
            return None

        peak, x, y = max(votes)
        bridge = False
        for score, other_x, other_y in votes:
            distance = abs(other_x - x)
            closes = abs(distance - self.width) <= .026*self.width
            if (abs(other_y-y) > .03*self.height or
                    (not closes and distance > .026*self.width)):
                if score > peak - .10:
                    return None  # two incompatible placements for this still
            elif closes and score >= .60:
                # Two different bank entries place *this same still* one
                # circumference apart. Its two overlaps can close the last
                # gap without its center having to reach the starting center.
                bridge = True

        left = min(a.x for a in self._bank.values())
        right = max(a.x for a in self._bank.values())
        if self.seam or bridge:
            # Preserve a single turn of anchors even on repeated revolutions.
            x -= round((x - (left + right)/2) / self.width) * self.width
        elif max(x, right) - min(x, left) > 1.03*self.width:
            return None  # an unsupported wrap cannot extend the chain forever
        self.seam |= bridge
        new.x, new.y = x, y
        slot = round(18 * x / self.width)
        if slot not in self._bank or new.sharpness > self._bank[slot].sharpness:
            self._bank[slot] = new
        return x, y
