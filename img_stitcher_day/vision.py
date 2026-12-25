"""Guided, near-frontal tube capture on a plain contrasting background.

This is a silhouette and motion model, not a trained object recognizer. Distinct
printing must stay visible through each turn. Unsupported motion never advances
coverage. Angles are relative to the first usable view, not camera calibration.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product

import cv2
import numpy as np

from .label_views import LabelTrack, _Candidate, labels_in_guide
from .still_angles import StillAngles
from .models import Box, Frame, Image, Patch, Progress, Reconstruction, Region, TubeStill, View

_COLUMNS, _ROWS = 36, 12  # one cell spans 10 degrees and 1/12 of the sidewall


@dataclass(frozen=True)
class _Tube:
    cx: float  # at mid-height, in the original frame
    slope: float
    diameter: float
    top: int
    bottom: int
    box: Box

    @property
    def height(self) -> int:
        return self.bottom - self.top

    def axis(self, y):
        return self.cx + self.slope * (y - (self.top + self.bottom) / 2)


def _peaks(y, x, slope, height, width):
    # Vote for a long edge at a small inclination. Broken side edges are
    # common on transparent tubes and where a hand enters at the ends.
    pos = np.rint(x - slope * (y - height / 2)).astype(int).clip(0, width - 1)
    votes = np.bincount(pos, minlength=width).astype(np.float32)
    votes = np.convolve(votes, [1, 1, 1, 1, 1], mode="same")
    order = np.flatnonzero(votes > .19 * height)
    result = []
    for i in order[np.argsort(-votes[order])]:
        if all(abs(i - other) > 5 for other in result):
            result.append(i)
    return result


def _search_area(image: Image, guide: Box | None) -> Box:
    """Add background around the guide for edge votes, never for framing."""
    h, w = image.shape[:2]
    if guide is None:
        return 0, 0, w, h
    if (not isinstance(guide, tuple) or len(guide) != 4 or
            any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in guide)):
        raise ValueError("Guide must be an integer (x, y, width, height) in frame pixels.")
    x, y, width, height = map(int, guide)
    if (min(x, y) < 0 or min(width, height) <= 0 or
            x + width > w or y + height > h):
        raise ValueError("Guide must have positive dimensions and fit inside the frame.")
    mx = max(10, round(.22 * width), round(.05 * height))
    my = max(10, round(.08 * height))
    x0, y0 = max(0, x - mx), max(0, y - my)
    return x0, y0, min(w, x + width + mx) - x0, min(h, y + height + my) - y0


def _tubes(image: Image, *, area: Box | None = None) -> list[_Tube]:
    """Fit parallel edges inside a search area and return full-frame geometry."""
    frame_h, frame_w = image.shape[:2]
    guided = area is not None
    ox, oy, iw, ih = area if guided else (0, 0, frame_w, frame_h)
    crop = image[oy:oy+ih, ox:ox+iw]
    scale = min(1., 360. / ih)
    h, w = round(ih * scale), round(iw * scale)
    if min(w, h) < (32 if guided else 80):
        return []
    small = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
    # A selected area supplies a location, never the tube's dimensions.
    # Short containers can be nearly as wide as they are tall.
    min_d, max_d = (7, min(w, h + 7)) if guided else (.052 * h, .30 * h)
    min_height, min_aspect = (.19 * h, 1.) if guided else (.47 * h, 3.1)
    smooth = cv2.GaussianBlur(small, (3, 3), .8)
    rim = max(2, w // 24)
    borders = np.concatenate((smooth[:, :rim], smooth[:, -rim:]), axis=1)
    background = np.median(borders.reshape(-1, 3), axis=0).astype(np.int16)
    distance = np.max(np.abs(smooth.astype(np.int16) - background), axis=2)
    grey = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    dx = cv2.Sobel(grey, cv2.CV_16S, 1, 0)
    mask = ((distance > 25) | (np.abs(dx) > 70)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 7), np.uint8))
    # Ignore narrow isolated edges from background objects.
    sign = np.diff(mask.astype(np.int8), axis=1)
    ly, lx = np.nonzero(sign == 1)
    ry, rx = np.nonzero(sign == -1)
    lx += 1
    ys = np.arange(h)
    centres = ys - h / 2
    ranked = []
    for slope in np.linspace(-.12, .12, 13):
        left = _peaks(ly, lx, slope, h, w)
        right = _peaks(ry, rx, slope, h, w)
        for a, b in product(left, right):
            if not min_d < b - a < max_d:
                continue
            # Locate each edge in a narrow band around its predicted position.
            l = np.rint(a + slope * centres).astype(int)
            r = l + b - a
            offsets = np.arange(-3, 4)
            il = (l[:, None] + offsets).clip(1, w - 2)
            ir = (r[:, None] + offsets).clip(1, w - 2)
            ml = sign[ys[:, None], il - 1] == 1
            mr = sign[ys[:, None], ir] == -1
            support = ml.any(axis=1) & mr.any(axis=1)
            if support.sum() < h * .19:
                continue
            # Refine the shared axis in the rows with both sides exposed.
            rows = ys[support]
            al = il[rows, ml[support].argmax(axis=1)]
            ar = ir[rows, mr[support].argmax(axis=1)]
            axis = (al + ar) * .5
            mid = rows.mean()
            tilt = np.dot(axis, rows - mid) / np.sum((rows - mid) ** 2)
            xmid = axis.mean() + tilt * (h / 2 - mid)
            diam = float(np.median(ar - al + 1))
            x = xmid + tilt * centres
            xgrid = np.rint(x[:, None] + diam * np.linspace(-.45, .45, 15)).astype(int)
            hits = mask[ys[:, None], xgrid.clip(0, w - 1)].mean(axis=1)
            seen = ((hits > .14) | support).astype(np.uint8)[:, None]
            band = cv2.morphologyEx(seen, cv2.MORPH_CLOSE, np.ones((11, 1), np.uint8))
            bounds = np.diff(np.r_[0, band[:, 0], 0].astype(int))
            for top, end in zip(np.flatnonzero(bounds == 1), np.flatnonzero(bounds == -1)):
                height = end - top
                if (height < min_height or not min_aspect < height / diam < 12 or
                        support[top:end].sum() < .30 * height or abs(tilt) > .14):
                    continue
                cx = ox + (xmid + tilt * ((top + end - h) / 2)) / scale
                diameter = diam / scale
                pad = .65 * diameter + abs(tilt) * height / (2 * scale)
                x0, x1 = max(0, int(cx - pad)), min(frame_w, int(np.ceil(cx + pad)))
                y0, y1 = oy + round(top / scale), oy + min(ih, round(end / scale))
                tube = _Tube(float(cx), float(tilt), diameter, y0, y1,
                             (x0, y0, x1 - x0, y1 - y0))
                rank = support[top:end].sum() - 2 * np.std(ar - al)
                if guided:
                    # A wide guide can contain two upright tubes. Down-rank
                    # cross-pairings of their outer edges over a background
                    # gap so both actual silhouettes survive deduplication.
                    rank *= hits[top:end].mean()
                ranked.append((rank, tube))
    unique = []
    for _, tube in sorted(ranked, key=lambda pair: -pair[0]):
        if all(abs(tube.cx - prev.cx) > .5 * (tube.diameter + prev.diameter)
               for prev in unique):
            unique.append(tube)
    return unique


def _in_guide(image: Image, guide: Box | None, area: Box) -> list[_Tube]:
    if guide is None:
        return _tubes(image)
    gx, gy, gw, gh = guide
    return [t for t in _tubes(image, area=area)
            if gx <= t.cx < gx + gw and gy <= (t.top+t.bottom)/2 < gy + gh]


@dataclass(frozen=True)
class Sight:
    """One unambiguous object, with distinct full-body and label evidence."""
    box: Box
    tube: _Tube | None
    label: _Candidate | None


def locate_still(image: Image, guide: Box | None) -> Sight | None:
    """A visible cap/label pair may trigger capture even when the base is hidden."""
    area = _search_area(image, guide)
    h, w = image.shape[:2]
    gx, gy, gw, gh = guide if guide is not None else (0, 0, w, h)
    labels = labels_in_guide(image, guide)
    if len(labels) > 1:
        return None
    label = labels[0] if labels else None
    bodies = []
    for tube in _in_guide(image, guide, area):
        radius = (tube.diameter + abs(tube.slope)*tube.height) / 2
        if (tube.diameter < 40 or tube.top <= 0 or tube.bottom >= h or
                tube.top < gy or tube.bottom > gy+gh or tube.cx-radius < gx or
                tube.cx+radius > gx+gw or tube.cx-radius <= 0 or tube.cx+radius >= w):
            continue
        if guide is None and (tube.height < .55*h or tube.top < .015*h or tube.bottom > .985*h):
            continue
        left, top, width, height = tube.box
        x = max(left, gx)
        bodies.append(replace(tube, box=(x, top, min(left+width, gx+gw)-x, height)))
    if len(bodies) > 1:
        return None
    if bodies:
        body = bodies[0]
        if label:
            x, y, width, height = label.box
            if (abs(x+width/2-body.cx) > .6*body.diameter
                    or not body.top <= y+height/2 < body.bottom):
                return None
        return Sight(body.box, body, label)
    if label:
        return Sight(label.box, None, label)
    return None


def photo_view(image: Image) -> View:
    """Extract one unwarped view without claiming a turn or inventing a timestamp."""
    candidates = _tubes(image)
    if len(candidates) != 1:
        raise ValueError("A photo needs one clearly outlined upright tube.")
    x, y, w, h = candidates[0].box
    if (x <= 0 or y <= 0 or x + w >= image.shape[1] or y + h >= image.shape[0]):
        raise ValueError("Include both ends and the full width of the tube.")
    return View(0, None, image[y:y+h, x:x+w].copy(), (x, y, w, h))


@dataclass
class _Anchor:
    signal: np.ndarray
    x: float
    y: float


def _signal(band: Image) -> np.ndarray:
    # High-pass the ink instead of tracking changes in illumination or the
    # stationary silhouette. A fixed horizontal edge cannot establish rotation.
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    signal = cv2.Sobel(cv2.GaussianBlur(gray, (3, 3), .7), cv2.CV_32F, 1, 0)
    return np.clip(signal, -180., 180.)


def _offset(reference: np.ndarray, current: np.ndarray, strict: bool):
    """Find signed horizontal arc length and vertical jitter, in panorama px."""
    h, w = current.shape
    px, py = w // 5, h // 10
    query = current[py:h-py, px:w-px]
    if np.std(query) < 8:
        return None
    match = cv2.matchTemplate(reference, query, cv2.TM_CCORR_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(match)
    if best < (.68 if strict else .43) or x in (0, 2*px) or y in (0, 2*py):
        return None
    # A second credible horizontal position is unsafe, e.g. repeated text.
    others = np.abs(np.arange(match.shape[1]) - x) > max(3, w // 20)
    if np.max(match[:, others]) > best - (.10 if strict else .055):
        return None

    def vertex(a, b, c):
        curvature = 2 * b - a - c
        return float((c - a) / (2 * curvature)) if curvature > 1e-6 else 0.

    return (x - px + vertex(match[y, x - 1], best, match[y, x + 1]),
            y - py + vertex(match[y - 1, x], best, match[y + 1, x]))


def _band_map(tube: _Tube, width: int, height: int, xoffset=0., yoffset=0.):
    # The visible half-cylinder projects as x = axis + R sin(theta).
    # Work with the central 120 degrees and score an even narrower strip.
    cols = np.arange(-width // 6, width // 6, dtype=np.float32) + .5 - xoffset
    rows = np.arange(height, dtype=np.float32) + .5 - yoffset
    y = tube.top + tube.height * (.12 + .85 * rows / height)
    # Rotate the radial displacement perpendicular to the fitted axis.
    # The diameter is measured in horizontal scanlines, hence the factor.
    radial = (.5 * tube.diameter / (1 + tube.slope**2)
              * np.sin(cols * (2 * np.pi / width)))
    x = tube.axis(y[:, None]) + radial
    yy = y[:, None] - tube.slope * radial
    return x.astype(np.float32), yy.astype(np.float32)


def _bad_pixels(frame: Image, tube: _Tube, band: Image, ymap, area: Box) -> np.ndarray:
    """Detect glaring highlights and occluders continuous with the outer hand."""
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    # Narrow bright streaks can erase text. Do not mask a whole white label.
    k = max(3, int(w * .15) | 1)
    bright = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT,
                               np.ones((max(1, h // 90), k), np.uint8))
    streak = ((bright > 28) & (gray > 237)).astype(np.uint8)
    streak = cv2.morphologyEx(streak, cv2.MORPH_OPEN,
                               np.ones((max(4, h // 24), 1), np.uint8))
    bad = (streak != 0) | (ymap < tube.top + .085*tube.height) | (ymap >= tube.bottom)
    # Compare color to a point just outside the tube. This handles colored
    # gloves without assuming one skin tone. Exclude background-colored samples.
    y = np.rint(ymap[:, w // 2]).astype(int).clip(0, frame.shape[0] - 1)
    work = band.astype(np.int16)
    for direction in (-1, 1):
        outer = np.rint(tube.axis(y) + direction * .61 * tube.diameter).astype(int)
        sample = frame[y, outer.clip(0, frame.shape[1]-1)].astype(np.int16)
        border = area[0] if direction < 0 else area[0] + area[2] - 1
        background = frame[y, border].astype(np.int16)
        foreign = np.max(np.abs(sample - background), axis=1) > 36
        similar = np.max(np.abs(work - sample[:, None]), axis=2) < 32
        bad |= similar & foreign[:, None]
    return bad


@dataclass
class _Piece:
    raw: Image
    frame: int
    time_ms: int
    x: int
    y: int


class Tracker:
    """One attempt. Feed consecutive BGR frames, then retrieve the reconstruction.

    Progress.coverage counts readable tiles and can reach 1 before the starting
    landmark has reappeared. Only Progress.complete signals sidewall completion.
    A terminal Progress.lost requires a fresh Tracker for the next tube.
    """

    def __init__(self, *, sparse=False):
        self._width = self._height = 0
        self._panorama: Image | None = None
        self._pose: _Anchor | None = None
        self._left: _Anchor | None = None
        self._right: _Anchor | None = None
        self._tube: _Tube | None = None
        self._guide: Box | None = None
        self._cap: np.ndarray | None = None
        self._paused = False
        self._seam = False
        self._lost = False
        self._scores = np.zeros((_ROWS, _COLUMNS), np.float32)
        self._pieces: dict[tuple[int, int], _Piece] = {}
        self._views: dict[int, tuple[float, View]] = {}
        self._stills: dict[int, tuple[float, TubeStill]] = {}
        self._sparse = sparse
        self._angles: StillAngles | None = None
        self._labels = LabelTrack(preselected=sparse)
        self._unregistered: dict[int, tuple[float, View]] = {}

    def _progress(self, cue: str, box: Box | None = None) -> Progress:
        covered = self._scores > 0
        needs_view = ~np.all(covered, axis=0)
        edges = np.diff(np.r_[0, needs_view, 0].astype(int))
        gaps = [(float(i * 360 / _COLUMNS), float(j * 360 / _COLUMNS))
                for i, j in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]
        complete = self._seam and not gaps and not self._lost and not self._paused
        return Progress(float(covered.mean()), cue, complete, self._lost, box,
                        gaps, self._panorama.copy() if self._panorama is not None else None,
                        self._seam)

    def _pause(self, cue: str, box: Box | None = None) -> Progress:
        self._paused = self._pose is not None
        if self._pose is None and self._labels.outside:
            cue = "A possible label is outside the guide. Move the box over the tube."
        elif self._pose is None and self._labels.box is not None:
            box = self._labels.box
            cue = "Label in view. For a full wrap, show both ends against a plain background."
        return self._progress(cue, box)

    def _reject(self) -> Progress:
        self._lost = True
        return self._progress("Tube identity changed. Start a new attempt.")

    def _register(self, signal: np.ndarray) -> tuple[float, float] | None:
        # Keep a keyframe until a meaningful displacement. Integrating tiny
        # noisy inter-frame changes while the operator pauses causes drift.
        anchor = self._pose
        if anchor is None:
            if _offset(signal, signal, True) is None:
                return None
            self._left = self._right = self._pose = _Anchor(signal, 0., 0.)
            return 0., 0.
        delta = _offset(anchor.signal, signal, self._paused)
        if delta is None:
            return None
        x, y = anchor.x + delta[0], anchor.y + delta[1]
        if abs(y) > .065 * self._height:
            return None

        # Match the opposite end of the observed arc. Starting at the label
        # front and sweeping both ways can close a loop at the back. Repeated
        # partial turns never accumulate unsigned travel credit.
        if not self._seam:
            for endpoint, direction in ((self._left, 1), (self._right, -1)):
                phase = x - endpoint.x - direction * self._width
                if abs(phase) >= .085 * self._width:
                    continue
                match = _offset(endpoint.signal, signal, True)
                if (match is not None and abs(phase - match[0]) < .036 * self._width
                        and abs(endpoint.y + match[1]) <= .065 * self._height):
                    self._seam = True
                    x = endpoint.x + direction * self._width + match[0]
                    y = endpoint.y + match[1]
                    self._pose = _Anchor(signal, x, y)
                    return x, y
            if x < self._left.x:
                self._left = _Anchor(signal, x, y)
            if x > self._right.x:
                self._right = _Anchor(signal, x, y)
        if abs(delta[0]) > .022 * self._width or abs(delta[1]) > .025 * self._height:
            self._pose = _Anchor(signal, x, y)
        return x, y

    def _paint(self, frame: Frame, tube: _Tube, x: float, y: float, area: Box):
        cw, ch = self._width // _COLUMNS, self._height // _ROWS
        # Put the first visible landmark in the middle, away from the flat
        # image boundary. Negative positions wind in the opposite direction.
        centre = round(x) + self._width // 2
        xm, ym = _band_map(tube, self._width, self._height, x - round(x), y)
        band = cv2.remap(frame.image, xm, ym, cv2.INTER_LINEAR)
        bad = _bad_pixels(frame.image, tube, band, ym, area)
        gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        edges = cv2.Laplacian(gray, cv2.CV_32F)
        blur = occluded = 0
        for col in range(_COLUMNS):
            dx = ((col * cw - centre + self._width // 2) % self._width
                  - self._width // 2)
            # Ignore the compressed flanks even where their texture helped
            # registration. Take the best original patch without blending ink.
            angle = abs((dx + cw / 2) / self._width) * 360
            if angle > 45:
                continue
            left = dx + self._width // 6
            for row in range(_ROWS):
                top = row * ch
                window = np.s_[top:top+ch, left:left+cw]
                if bad[window].mean() >= .04:
                    occluded += 1
                    continue
                tile = gray[window]
                span = int(tile.max()) - int(tile.min())
                sharp = float(np.sqrt(np.mean(edges[window] ** 2)))
                # A clear unprinted surface is valid. Reject broad transitions
                # where print exists but has no high-frequency edge.
                if span > 50 and sharp < .035 * span:
                    blur += 1
                    continue
                quality = (1 - .65 * (angle / 45)**2) * (1 + min(sharp / 30, 1.5))
                if quality <= self._scores[row, col]:
                    continue
                xx, yy = xm[window], ym[window]
                x0, y0 = int(np.floor(xx.min())), int(np.floor(yy.min()))
                x1, y1 = int(np.ceil(xx.max())) + 1, int(np.ceil(yy.max())) + 1
                if x0 < 0 or y0 < 0 or x1 > frame.image.shape[1] or y1 > frame.image.shape[0]:
                    continue
                self._scores[row, col] = quality
                raw = frame.image[y0:y1, x0:x1].copy()
                self._pieces[row, col] = _Piece(raw, frame.index, frame.time_ms, x0, y0)
                self._panorama[top:top+ch, col*cw:(col+1)*cw] = band[window]

        # Retain the sharpest whole tube view per eighth turn, separately
        # from the unmodified pixels contributing to each panorama patch.
        view_slot = round(8 * x / self._width) % 8
        still_slot = round(24 * x / self._width) % 24
        quality = float(np.mean(np.abs(edges))) * (1. - float(bad.mean()))
        for_ocr = view_slot not in self._views or quality > self._views[view_slot][0]
        for_stitch = still_slot not in self._stills or quality > self._stills[still_slot][0]
        if for_ocr or for_stitch:
            x0, y0, w, h = tube.box
            view = TubeStill(frame.index, frame.time_ms, frame.image[y0:y0+h, x0:x0+w].copy(),
                             tube.box, tube.cx - x0, tube.slope, .5 * tube.diameter)
            if for_ocr:
                self._views[view_slot] = (quality, view)
            if for_stitch:
                self._stills[still_slot] = (quality, view)
        return blur, occluded

    def update(self, frame: Frame, *, guide: Box | None = None,
               sight: Sight | None = None) -> Progress:
        """Limit detection to an optional movable (x, y, width, height) guide.

        The guide and every reported location use original frame pixels.
        Moving the guide never moves, rescales or clears the existing evidence.
        """
        image = frame.image
        area = _search_area(image, guide)
        if self._lost:
            return self._reject()
        if sight is not None:
            tubes = [sight.tube] if sight.tube else []
        else:
            self._labels.update(frame, guide)
            tubes = _in_guide(image, guide, area)
        h, w = image.shape[:2]
        if guide is not None:
            gx, gy, gw, gh = map(int, guide)
        if len(tubes) > 1:
            return self._pause("Show only the original tube in the frame.")
        if not tubes:
            if sight is not None:
                self._labels.update(frame, guide, detected=[sight.label])
                return self._pause("Label visible. Show the base and both edges for full coverage.", sight.box)
            if guide is not None:
                return self._pause("Fit the guide around one upright tube against a plain background.")
            return self._pause("Center one upright tube against a plain contrasting background.")
        tube = tubes[0]
        # Padding a source crop for review can legitimately reach the border.
        # Only the physical sidewall and ends constrain visibility.
        radius = (tube.diameter + abs(tube.slope) * tube.height) / 2
        if (tube.top <= 0 or tube.bottom >= h or
                (guide is None and (tube.top < .015*h or tube.bottom > .985*h)) or
                tube.cx - radius <= 0 or tube.cx + radius >= w):
            return self._pause("Move back to show the entire tube, cap to base.", tube.box)
        if guide is not None:
            if (tube.top < gy or tube.bottom > gy + gh or
                    tube.cx - radius < gx or tube.cx + radius > gx + gw):
                return self._pause("Expand or move the guide to include the whole tube.", tube.box)
        if (guide is None and tube.height < .55*h) or tube.diameter < 40:
            return self._pause("Move closer and keep both ends visible.", tube.box)
        if sight is None and guide is None and abs(tube.cx - w/2) > .17*w:
            return self._pause("Center the tube in the guide.", tube.box)

        # Gross silhouette or cap discontinuity invalidates this attempt.
        d = tube.diameter
        cap_centre = tube.axis(tube.top + .06*tube.height)
        cap = image[tube.top + round(.02*tube.height):tube.top + round(.10*tube.height),
                    round(cap_centre - .22*d):round(cap_centre + .22*d)]
        color = np.median(cap.reshape(-1, 3), axis=0)
        if self._tube is not None:
            old = self._tube
            # Compare in the camera coordinate system even while the guide
            # moves. Do not let a drag substitute a similarly sized tube.
            guided = guide is not None or self._guide is not None
            if (abs(tube.cx - old.cx) > old.diameter or
                    (guided and abs(tube.top + tube.bottom - old.top - old.bottom) > old.height) or
                    abs(tube.height / old.height - 1) > .25 or
                    abs(tube.diameter / old.diameter - 1) > .30 or
                    np.linalg.norm((color - color.mean()) -
                                   (self._cap - self._cap.mean())) > 95):
                return self._reject()
            if guide != self._guide:
                self._paused = True  # require a strong match to existing print

        if sight is not None:
            self._labels.update(frame, guide, detected=[sight.label] if sight.label else [])
        if self._panorama is None:
            self._width = _COLUMNS * max(5, round(np.pi * d / _COLUMNS))
            self._height = _ROWS * round(.85 * tube.height / _ROWS)
        xm, ym = _band_map(tube, self._width, self._height)
        band = cv2.remap(image, xm, ym, cv2.INTER_LINEAR)
        if self._sparse:
            if self._panorama is None:
                self._angles = StillAngles(self._width, self._height)
            position = self._angles.register(band)
            self._seam = self._angles.seam
        else:
            position = self._register(_signal(band))
        if position is None:
            if self._sparse:
                # A clear outline can support liquid estimation even with
                # too little print to determine its angular position.
                if self._tube is None:
                    self._tube, self._cap = tube, color
                slot = frame.time_ms // 500
                sharpness = float(cv2.Laplacian(band, cv2.CV_32F).var())
                if slot not in self._unregistered or sharpness > self._unregistered[slot][0]:
                    x, y, width, height = tube.box
                    crop = image[y:y+height, x:x+width].copy()
                    view = View(frame.index, frame.time_ms, crop, tube.box)
                    self._unregistered[slot] = sharpness, view
                    if len(self._unregistered) > 8:
                        del self._unregistered[min(self._unregistered, key=lambda i: self._unregistered[i][0])]
                return self._pause("Show sharp print overlapping a previous still.", tube.box)
            if self._pose is None:
                return self._pause("Face clear, distinctive print toward the camera.", tube.box)
            return self._pause("Turn back slowly to the last clear label area.", tube.box)

        if self._panorama is None:
            self._panorama = np.zeros((self._height, self._width, 3), np.uint8)
            self._cap = color
        self._tube, self._guide, self._paused = tube, guide, False
        blur, occluded = self._paint(frame, tube, *position, area)
        if self._seam and np.all(self._scores > 0):
            cue = "Sidewall complete."
        elif occluded > 4:
            cue = "Move fingers or glare off the label. Revisit the gaps."
        elif blur > 4:
            cue = "Slow down and bring the label into focus."
        elif self._seam:
            cue = "Turn back to fill the missing areas."
        elif np.all(self._scores > 0):
            cue = "Keep turning until the first and last views overlap."
        else:
            cue = "Turn slowly and keep the tube upright."
        return self._progress(cue, tube.box)

    def finish(self) -> Reconstruction:
        """Return observed pixels only. Black gaps are absent from the patch map."""
        patches, images = [], {}
        cw, ch = self._width // _COLUMNS, self._height // _ROWS
        for (row, col), piece in sorted(self._pieces.items()):
            # Keys include the original frame and source crop origin. The
            # source Region is local to the retained, unresampled evidence.
            key = f"patch_{piece.frame}_{piece.x}_{piece.y}_{row}_{col}"
            h, w = piece.raw.shape[:2]
            images[key] = piece.raw
            source = Region(key, (0, 0, w, h), piece.frame, piece.time_ms)
            patches.append(Patch((col*cw, row*ch, cw, ch), source, (piece.x, piece.y, w, h)))
        views = [v for _, v in self._views.values()]
        if self._sparse and not views:
            views = [v for _, v in self._unregistered.values()]
        # Use one identity-bound sequence for a stitch. These geometries are
        # estimated differently and must not be concatenated across tracks.
        measured = sorted((v for _, v in self._stills.values()), key=lambda v: v.index)
        labeled = self._labels.stills(views)
        stills = measured if len(measured) >= len(labeled) else labeled
        return Reconstruction(self._panorama, views, patches, images, self._labels.views(views), stills)

