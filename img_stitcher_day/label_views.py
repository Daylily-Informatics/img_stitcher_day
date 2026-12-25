"""Track visible printed side labels independently of cylindrical registration."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .estimates import _COLORS, _hue
from .models import Box, Frame, LabelView, View


@dataclass(frozen=True)
class _Candidate:
    cap: Box
    box: Box
    color: str
    score: float


def _paper(mask: np.ndarray, cap: Box) -> Box | None:
    """Find a long light label, aligned immediately below a solid cap."""
    x, y, w, h = cap
    axis = x + w / 2
    # Search below the cap, not in the surrounding wall or the hand. A light
    # background can otherwise join the paper into a single wide component.
    margin = round(.07*w)
    left, top = max(0, x - margin), y + round(.9 * h)
    window = mask[top:y+h+7*w, left:x+w+margin]
    if window.shape[0] < w:
        return None
    # Bridge gaps in the light paper from thin lines, logos and vertical print.
    k = max(3, round(.09*w) | 1)
    blobs = cv2.morphologyEx(window, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    contours, _ = cv2.findContours(blobs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    matches = []
    for contour in contours:
        a, b, width, height = cv2.boundingRect(contour)
        if not .36*w <= width <= 1.3*w or height < max(.95*w, 1.25*width):
            continue
        if top + b > y + h + .40*w or abs(left + a + width/2 - axis) > .45*w:
            continue
        if cv2.contourArea(contour) < .52 * width * height:
            continue
        matches.append((left + a, top + b, width, height))
    return matches[0] if len(matches) == 1 else None


def _labels(image: np.ndarray) -> list[_Candidate]:
    """Locate cap/label pairs using local color and geometry, without a background model."""
    ih, iw = image.shape[:2]
    scale = min(1., 450 / ih)
    small = cv2.resize(image, (max(1, round(iw*scale)), max(1, round(ih*scale))),
                       interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    paper = cv2.inRange(hsv, (0, 0, 165), (179, 55, 255))
    hue, sat, val = cv2.split(hsv)
    color_map = cv2.LUT(hue, _HUE_TABLE)
    color_map[(sat < 40) | (val < 70)] = 255
    candidates = []
    for code, color in enumerate(_COLORS):
        channel = cv2.compare(color_map, code, cv2.CMP_EQ)
        channel = cv2.morphologyEx(channel, cv2.MORPH_CLOSE, _KERNEL)
        contours, _ = cv2.findContours(channel, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cap = cv2.boundingRect(contour)
            if w < max(12, scale*38) or not .35*w <= h <= 1.8*w:
                continue
            # An outer contour includes holes. A hand wrapped around the cap
            # can enclose it while containing almost none of its actual color.
            patch = color_map[y:y+h, x:x+w]
            core = patch[h//4:3*h//4, w//4:3*w//4]
            if np.mean(patch == code) < .56 or np.mean(core == code) < .68:
                continue
            label = _paper(paper, cap)
            if label is None:
                continue
            lx, ly, lw, lh = label
            ink = small[ly:ly+lh, lx:lx+lw]
            gray = cv2.cvtColor(ink, cv2.COLOR_BGR2GRAY)
            # Require interior strokes, not just a vertical seam in the room.
            strokes = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, _KERNEL)
            if np.mean(strokes > 28) < .008:
                continue
            score = float(cv2.Laplacian(gray, cv2.CV_32F).var() * np.sqrt(lw*lh))
            pad = round(.06*w)
            x0 = max(0, round((min(x, lx)-pad)/scale))
            x1 = min(iw, round((max(x+w, lx+lw)+pad)/scale))
            y0, y1 = round(y/scale), min(ih, round((ly+lh+pad)/scale))
            native_cap = tuple(round(v/scale) for v in cap)
            candidates.append(_Candidate(native_cap, (x0, y0, x1-x0, y1-y0), color, score))
    # Some manufacturers repeat the cap color as a small symbol on the
    # printed label. A nested symbol must not split an otherwise continuous
    # turn. Distinct silhouettes and side-by-side caps stay ambiguous.
    return [c for c in candidates if not any(
        _printed_mark(c, parent) for parent in candidates if parent is not c)]


def _printed_mark(candidate: _Candidate, parent: _Candidate) -> bool:
    _, top, diameter, height = parent.cap
    x, y, w, h = candidate.box
    left, start, width, extent = parent.box
    return (candidate.color == parent.color and candidate.cap[2] < .3 * diameter
            and y >= top + .85 * height and y+h <= start+extent
            and left <= x and x+w <= left+width)


def labels_in_guide(image, guide: Box | None) -> list[_Candidate]:
    """Detect inside the guide, then express all evidence in camera coordinates."""
    if guide is None:
        return _labels(image)
    x, y, w, h = guide

    def translate(box):
        return x + box[0], y + box[1], box[2], box[3]

    return [_Candidate(translate(c.cap), translate(c.box), c.color, c.score)
            for c in _labels(image[y:y+h, x:x+w])]


_HUE_TABLE = _hue(np.arange(256)).astype(np.uint8)
_KERNEL = np.ones((5, 5), np.uint8)
_STILL_MS = 125  # eight opportunities per second, independent of input fps
_MAX_STILLS = 128
_Samples = dict[int, tuple[float, LabelView]]


def _same_observation(label: LabelView, full: View) -> bool:
    x, y, w, h = label.source_box
    a, b, width, height = full.source_box
    return (label.index == full.index and a <= x+w/2 < a+width
            and b <= y+h/2 < b+height)


class LabelTrack:
    """Keep sharp crops from one continuous cap track. Never claim angular coverage."""

    def __init__(self, *, preselected: bool = False):
        self._preselected = preselected
        self._last: _Candidate | None = None
        self._last_time = 0
        self._hits = 0
        self._best: _Samples = {}
        self._longest: _Samples = {}
        self._stills: _Samples = {}
        self._longest_stills: _Samples = {}
        self._interval = _STILL_MS
        self._longest_hits = 0
        self.outside = False
        self.box: Box | None = None

    def _end(self):
        if self._hits > self._longest_hits:
            self._longest, self._longest_hits = self._best, self._hits
            self._longest_stills = self._stills
        self._best = {}
        self._stills = {}
        self._interval = _STILL_MS
        self._hits = 0
        self._last = None

    def _still_slot(self, time_ms: int) -> int:
        # Coarsen the whole turn, retaining the sharper crop from each pair
        # of adjacent intervals. A long turn must not evict its beginning.
        slot = time_ms // self._interval
        while len(self._stills) >= _MAX_STILLS and slot not in self._stills:
            merged: _Samples = {}
            for key, entry in self._stills.items():
                pair = key // 2
                if pair not in merged or entry[0] > merged[pair][0]:
                    merged[pair] = entry
            self._stills = merged
            self._interval *= 2
            slot //= 2
        return slot

    def update(self, frame: Frame, guide: Box | None, *, detected=None):
        found = _labels(frame.image) if detected is None else detected
        expired = not self._preselected and frame.time_ms - self._last_time > 750
        self.outside = False
        self.box = None
        if guide is not None:
            gx, gy, gw, gh = guide
            inside = []
            for candidate in found:
                x, y, w, h = candidate.box
                if gx <= x+w/2 < gx+gw and gy <= y+h/2 < gy+gh:
                    inside.append(candidate)
            self.outside = bool(found and not inside)
            found = inside
        if len(found) != 1:
            if len(found) > 1 or expired:
                self._end()
            return
        obj = found[0]
        x, y, w, h = obj.cap
        # With preselected stills, the sampler already matched or excluded
        # each candidate against the active subject before it reached us.
        if self._last is not None and detected is None:
            ox, oy, ow, _ = self._last.cap
            if (self._last.color != obj.color or abs(x-ox) > ow or abs(y-oy) > ow or
                    abs(w/ow-1) > .35 or expired):
                self._end()
        self._last, self._last_time = obj, frame.time_ms
        self._hits += 1
        if self._hits >= 3:
            self.box = obj.box
        # Keep temporal diversity as the tube turns. Side labels may share
        # none of the texture needed to align them to a panorama.
        slot = frame.time_ms // 1000
        still = self._still_slot(frame.time_ms)
        keep_ocr = slot not in self._best or obj.score > self._best[slot][0]
        keep_still = still not in self._stills or obj.score > self._stills[still][0]
        if not (keep_ocr or keep_still):
            return
        left, top, width, height = obj.box
        view = LabelView(frame.index, frame.time_ms,
                         frame.image[top:top+height, left:left+width].copy(),
                         obj.box, (x-left, y-top, w, h), obj.color)
        # Both selectors may retain this same native-resolution crop.
        if keep_still:
            self._stills[still] = obj.score, view
        if keep_ocr:
            self._best[slot] = obj.score, view
            if len(self._best) > 12:
                del self._best[min(self._best, key=lambda i: self._best[i][0])]

    def _selected(self, registered: list[View], *, dense: bool) -> list[LabelView]:
        # A registered subject and a partial track must not share observations
        # unless the two were actually seen together at the same position. Use
        # the original OCR witnesses for both outputs, even on a long turn.
        # Sparse capture has already confirmed a subject across three probes.
        required = 1 if self._preselected else 3
        if max(self._hits, self._longest_hits) < required:
            return []
        if self._hits > self._longest_hits:
            track, stills = self._best, self._stills
        else:
            track, stills = self._longest, self._longest_stills
        if registered and not any(
            _same_observation(v, full) for _, v in track.values() for full in registered
        ):
            return []
        samples = stills if dense else track
        return [entry[1] for _, entry in sorted(samples.items())]

    def views(self, registered: list[View]) -> list[LabelView]:
        """Up to twelve sharp one-second selections for OCR."""
        return self._selected(registered, dense=False)

    def stills(self, registered: list[View]) -> list[LabelView]:
        """Chronological stitching candidates from the same single track as OCR."""
        return self._selected(registered, dense=True)

