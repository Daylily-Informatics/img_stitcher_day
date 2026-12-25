"""Flatten and register overlapping stills without asserting a full revolution.

Work in a finite, unwrapped coordinate system. There is no circular indexing,
synthetic seam, inpainting, or transfer of coverage to the live tracker.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from heapq import heappop, heappush
from itertools import combinations

import cv2
import numpy as np

from .models import Image, LabelView, Reconstruction, TubeStill


# Deproject only the part of the cylinder with useful horizontal resolution.
_HALF_ARC = np.deg2rad(62.)
_MISSING = (50, 37, 24)  # BGR, outside measured pixels


@dataclass(frozen=True)
class _Cylinder:
    # x at the top of the printed area and dx/dy in the source crop.
    x: float
    top: float
    slope: float
    radius: float
    height: float


@dataclass
class _Strip:
    source: TubeStill | LabelView
    geometry: _Cylinder
    pixels: Image
    valid: np.ndarray
    points: np.ndarray
    descriptors: np.ndarray
    sharpness: float


def _geometry(view: LabelView | TubeStill) -> _Cylinder | None:
    """Estimate the barrel independently of cap ridges and the background."""
    h, w = view.image.shape[:2]
    if isinstance(view, TubeStill):
        return _Cylinder(view.center - .38*h*view.slope, .12*h, view.slope, view.radius, .85*h)

    x, y, width, height = view.cap_box
    # The color segmentation can connect the cap to a printed symbol on
    # the shoulder. Look above that boundary for the start of the paper.
    top = y + round(.76 * height)
    axis = x + width / 2
    body = cv2.cvtColor(view.image[top:], cv2.COLOR_BGR2GRAY)
    # Both label rulings and barrel edges can establish a tilt. Do not let
    # short strokes in a character dominate the long straight edges.
    lines = cv2.HoughLinesP(cv2.Canny(body, 30, 90), 1, np.pi / 360,
                             max(12, len(body)//12), minLineLength=max(16, len(body)//6),
                             maxLineGap=max(3, len(body)//40))
    slopes = [0.]
    if lines is not None:
        for a, b, c, d in lines.reshape(-1, 4):
            if abs(c-a) < .20 * abs(d-b):
                slopes.append((c-a)/(d-b))
    slope = float(np.median(slopes))
    # Fit the opposed sides along the estimated axis. Favor edges supported
    # over the length of the barrel and keep cap overhang out of the label.
    rows = np.arange(len(body))
    edge = np.abs(cv2.Sobel(body, cv2.CV_32F, 1, 0))
    radii = np.linspace(.31, .49, 31) * width
    sides = []
    cap_offset = top - (y + height/2)
    for sign in (-1, 1):
        xx = np.rint(axis + slope * (rows[:, None] + cap_offset)
                     + sign * radii[None, :]).astype(int)
        signal = edge[rows[:, None], xx.clip(0, w-1)]
        votes = np.mean(np.minimum(signal / 80, 1.), axis=0)
        votes -= 8 * (radii/width - .4)**2
        sides.append(sign * radii[np.argmax(votes)])
    center = axis + cap_offset*slope + .5*sum(sides)
    # Use the white-paper extent for the axial scale, excluding the variable
    # amount of collar and clear plastic retained in each detector crop.
    left, right = max(0, int(axis - .48*width)), min(w, int(axis + .48*width))
    band = body[:, left:right]
    # Saturated ridges are not a paper edge, even under a bright lamp.
    saturation = cv2.cvtColor(view.image[top:, left:right], cv2.COLOR_BGR2HSV)[:, :, 1]
    light = (band >= np.percentile(band, 90) - 30) & (saturation < 52)
    rows = (light.mean(axis=1) > .22).astype(np.uint8)[:, None]
    rows = cv2.morphologyEx(rows, cv2.MORPH_OPEN, np.ones((max(3, width//20), 1), np.uint8))
    printed = np.flatnonzero(rows)
    if not printed.size or np.ptp(printed) < .5*len(body):
        return None
    first, last = int(printed[0]), int(printed[-1])
    return _Cylinder(float(center + first*slope), float(top+first), slope,
                     float((sides[1]-sides[0])/2), last-first+1)


def _strip(view, cylinder, size, sift) -> _Strip | None:
    w, h = size
    # Inverse orthographic projection onto the front of a tilted cylinder.
    angle = ((np.arange(w) + .5) / w * 2 - 1) * _HALF_ARC
    along = (np.arange(h)[:, None] + .5) * cylinder.height / h
    radial = cylinder.radius * np.sin(angle) / (1 + cylinder.slope**2)
    xx = (cylinder.x + cylinder.slope*along + radial).astype(np.float32)
    yy = (cylinder.top + along - cylinder.slope*radial).astype(np.float32)
    ih, iw = view.image.shape[:2]
    valid = ((xx >= 0) & (xx < iw-1) & (yy >= 0) & (yy < ih-1)).astype(np.uint8)
    if not valid.any():
        return None
    pixels = cv2.remap(view.image, xx, yy, cv2.INTER_LINEAR)
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    if isinstance(view, LabelView):
        # The mask guides selection only. Never modify or fill source pixels.
        light = gray >= np.percentile(gray[valid > 0], 90) - 32
        columns = (light.mean(axis=0) > .45).astype(np.uint8)[None, :]
        columns = cv2.morphologyEx(columns, cv2.MORPH_CLOSE,
                                    np.ones((1, max(3, w//9)), np.uint8))
        valid &= columns
        if not valid.any():
            return None
    # Exclude the projection border from feature detection, including its
    # interpolation footprint. A rectangle edge is not printed evidence.
    support = cv2.erode(valid, np.ones((9, 9), np.uint8), borderValue=0)
    features, desc = sift.detectAndCompute(gray, support)
    if desc is None or len(features) < 6:
        return None
    points = np.float32([f.pt for f in features])
    sharpness = float(cv2.mean(cv2.absdiff(gray, cv2.GaussianBlur(gray, (5, 5), 1)), mask=support)[0])
    # RootSIFT retains the distinction between weak and high contrast marks.
    desc = np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1))
    return _Strip(view, cylinder, pixels, valid, points, desc, sharpness)


def _join(left, right, matcher):
    """A signed similarity from right to left. Never assume chronological order."""
    # Repeated rules, barcode lines and blank paper are ambiguous unless
    # independent landmarks agree across a substantial area of the label.
    pairs = {}
    for best, other in matcher.knnMatch(right.descriptors, left.descriptors, k=2):
        if best.distance < .76 * other.distance:
            prev = pairs.get(best.trainIdx)
            if prev is None or best.distance < prev.distance:
                pairs[best.trainIdx] = best
    if len(pairs) < 6:
        return None
    a = left.points[list(pairs)]
    b = right.points[[p.queryIdx for p in pairs.values()]]
    height, width = left.pixels.shape[:2]
    matrix, selected = cv2.estimateAffinePartial2D(
        b, a, method=cv2.RANSAC, ransacReprojThreshold=max(2., width*.018))
    if matrix is None:
        return None
    keep = selected.ravel() != 0
    count = int(keep.sum())
    if count < max(6, .42 * len(pairs)):
        return None
    span = np.ptp(a[keep], axis=0)
    if span[0] < .09*width or span[1] < .09*height:
        return None
    scale = np.linalg.norm(matrix[:, 0])
    if not .79 <= scale <= 1.26 or matrix[0, 0] < .978*scale:
        return None
    center = np.array([width/2, height/2])
    dx, dy = matrix[:, :2] @ center + matrix[:, 2] - center
    if abs(dx) > .79*width or abs(dy) > .20*height:
        return None
    errors = np.linalg.norm(b[keep] @ matrix[:, :2].T + matrix[:, 2] - a[keep], axis=1)
    cost = (1 + float(np.median(errors))) / np.sqrt(count)
    return np.vstack((matrix, [0., 0., 1.])), float(cost), a[keep], b[keep]


def _align(poses, edges, width, height):
    """Fit all shared landmarks together. A loop in a partial turn is a
    return to a known view, not proof of a full rotation.
    """
    indices = {i: slice(3*n, 3*n+3) for n, i in enumerate(poses)}
    center = np.array([width/2, height/2])
    origin = np.eye(3)
    origin[:2, 2] = center
    initial = np.vstack([(poses[i] @ origin)[:2].T for i in poses])
    solved = initial
    terms = []
    for (i, j), (a, b) in edges.items():
        if i not in poses:
            continue
        rows = np.r_[indices[i], indices[j]]
        pair = np.column_stack([a - center, np.ones(len(a)), center - b, -np.ones(len(a))])
        terms.append((rows, pair))

    # Regularize scale and shear around the cylindrical projection. A weak
    # position prior fixes the origin without imposing a rotation direction.
    prior = np.tile([[1., 0.], [0., 1.], [0., 0.]], (len(poses), 1))
    prior[2::3] = initial[2::3]
    stiffness = np.tile([.72*width, .46*height, .12], len(poses))
    for _ in range(4):
        system = np.diag(stiffness**2)
        rhs = stiffness[:, None]**2 * prior
        for rows, pair in terms:
            error = np.linalg.norm(pair @ solved[rows], axis=1)
            # Repetitive printed fields can produce internally consistent
            # false matches. Limit their leverage on the other source poses.
            weight = 1 / (1 + (error / max(3., width*.024))**2)
            system[np.ix_(rows, rows)] += (pair.T * weight) @ pair
        solved = np.linalg.solve(system, rhs)
    inverse = np.linalg.inv(origin)
    return {i: np.vstack([solved[rows].T, [0., 0., 1.]]) @ inverse
            for i, rows in indices.items()}


def _components(strips):
    """Use the best supported paths, including returns to an earlier view."""
    graph = [[] for _ in strips]
    edges = {}
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    for i, j in combinations(range(len(strips)), 2):
        match = _join(strips[i], strips[j], matcher)
        if match is None:
            continue
        transform, cost, a, b = match
        edges[i, j] = a, b
        graph[i].append((j, transform, cost))
        graph[j].append((i, np.linalg.inv(transform), cost))
    remaining = {i for i, edges in enumerate(graph) if edges}
    while remaining:
        anchor = max(remaining, key=lambda i: sum(1/e[2] for e in graph[i]))
        poses = {anchor: np.eye(3)}
        queue = [(0., anchor)]
        distances = {anchor: 0.}
        while queue:
            cost, i = heappop(queue)
            if i not in remaining:
                continue
            remaining.remove(i)
            for j, edge, weight in graph[i]:
                if cost + weight < distances.get(j, np.inf):
                    distances[j] = cost + weight
                    poses[j] = poses[i] @ edge
                    heappush(queue, (cost + weight, j))
        height, width = strips[anchor].pixels.shape[:2]
        yield _align(poses, edges, width, height)


def _choose_strips(strips, poses, positions, width):
    """Keep one sharp representative of each near-identical camera angle."""
    chosen = []
    for i in sorted(poses, key=lambda n: -strips[n].sharpness):
        if all(abs(positions[i] - positions[j]) >= .14*width for j in chosen):
            chosen.append(i)
    return sorted(chosen, key=positions.get)


def _render(strips, poses):
    """Select the sharp, frontal source for each column, with no averaged ink."""
    height, width = strips[0].pixels.shape[:2]
    center = np.array([width / 2, height / 2, 1.])
    positions = {i: float((mat @ center)[0]) for i, mat in poses.items()}
    extent = np.ptp(list(positions.values()))
    if extent < .12*width:
        # A stationary subject can give excellent matches but no new side.
        return None
    chosen = _choose_strips(strips, poses, positions, width)
    if len(chosen) < 2:
        return None
    # Use an open strip; the left and right edges are never glued together.
    corners = np.array([[0, 0, 1], [width, 0, 1], [width, height, 1], [0, height, 1]])
    bounds = np.vstack([corners @ poses[i][:2].T for i in chosen])
    origin, y0 = np.floor(bounds.min(axis=0)).astype(int).tolist()
    length, output_height = (np.ceil(bounds.max(axis=0)).astype(int) - [origin, y0]).tolist()
    columns = np.arange(length) + origin
    ranks = np.zeros(length)
    owner = np.full(length, -1, dtype=int)
    warped = {}
    for i in chosen:
        strip = strips[i]
        transform = poses[i][:2].copy()
        transform[0, 2] -= origin
        transform[1, 2] -= y0
        valid = cv2.warpAffine(strip.valid, transform, (length, output_height), flags=cv2.INTER_NEAREST)
        moved = cv2.warpAffine(strip.pixels, transform, (length, output_height))
        warped[i] = transform, moved, valid
        off_axis = np.abs(columns-positions[i]) * 2/width
        rank = (np.maximum(0, 1-off_axis**2) * strip.sharpness**.28
                * np.minimum(valid.mean(axis=0)/.90, 1.))
        take = rank > ranks
        owner[take], ranks[take] = i, rank[take]

    occupied = np.flatnonzero(owner >= 0)
    if not occupied.size:
        return None
    start, stop = int(occupied[0]), int(occupied[-1])+1
    # Within each overlap, seek a quiet vertical seam through matching
    # background rather than cutting through a printed stroke.
    boundaries = np.flatnonzero(np.diff(owner))+1
    for boundary in boundaries:
        a, b = owner[boundary-1], owner[boundary]
        if a < 0 or b < 0 or a == b:
            continue
        window = max(2, width//10)
        xl, xr = max(start, boundary-window), min(stop, boundary+window)
        left = cv2.cvtColor(warped[a][1][:, xl:xr], cv2.COLOR_BGR2GRAY)
        right = cv2.cvtColor(warped[b][1][:, xl:xr], cv2.COLOR_BGR2GRAY)
        common = (warped[a][2][:, xl:xr] & warped[b][2][:, xl:xr]) > 0
        ink = np.maximum(0., 195. - np.minimum(left, right))
        cost = np.mean(np.where(common, cv2.absdiff(left, right) + .4*ink, 120.), axis=0)
        cost = np.convolve(np.pad(cost, 2, mode="edge"), np.ones(5)/5, mode="valid")
        seam = xl + int(np.argmin(cost + .17*np.abs(np.arange(xl, xr)-boundary)))
        run = slice(min(boundary, seam), max(boundary, seam))
        if np.all(owner[run] == (a if seam < boundary else b)):
            owner[run] = b if seam < boundary else a

    owner = owner[start:stop]
    canvas = np.full((output_height, stop-start, 3), _MISSING, np.uint8)
    sources = []
    images = {}
    for i in chosen:
        selected = owner == i
        if not np.any(selected):
            continue
        strip = strips[i]
        transform, moved, valid = warped[i]
        transform[0, 2] -= start
        take = selected[None, :] & (valid[:, start:stop] > 0)
        if not np.any(take):
            continue
        canvas[take] = moved[:, start:stop][take]
        edges = np.flatnonzero(np.diff(np.r_[False, selected, False]))
        view = strip.source
        images[view.key] = view.image
        sources.append({
            "image": view.key, "frame": view.index, "time_ms": view.time_ms, "box": view.source_box,
            "columns": edges.reshape(-1, 2).tolist(), "strip_to_section": transform.tolist(),
            "cylinder": asdict(strip.geometry),
        })
    if len(sources) < 2:
        return None
    metadata = {"sources": sources, "strip_size": [width, height],
                "strip_half_arc_degrees": float(np.rad2deg(_HALF_ARC))}
    return canvas, images, metadata


def flatten_partial(result: Reconstruction) -> None:
    """Attach independent, explicitly incomplete still mosaics to a reconstruction."""
    stills = result.stills
    sections = []
    info = {"status": "insufficient_views", "sections": sections, "stills": len(stills),
            "reason": "Show the printed side from at least two overlapping angles."}
    result.partial_label = info
    if len(stills) < 2:
        return
    usable = [(view, cylinder) for view in stills if (cylinder := _geometry(view)) is not None]
    if len(usable) < 2:
        info["reason"] = "Fewer than two stills show an identifiable label surface."
        return
    geometry = [cylinder for _, cylinder in usable]
    width = round(2 * _HALF_ARC * float(np.median([c.radius for c in geometry])))
    height = round(float(np.median([c.height for c in geometry])))
    sift = cv2.SIFT_create(nfeatures=300, contrastThreshold=.016)
    strips = []
    for view, cylinder in usable:
        strip = _strip(view, cylinder, (width, height), sift)
        if strip is not None:
            strips.append(strip)
    info["textured_stills"] = len(strips)
    pieces = []
    for poses in _components(strips):
        rendered = _render(strips, poses)
        if rendered is not None:
            pieces.append(rendered)
    if not pieces:
        info.update(status="insufficient_overlap",
                    reason="Distinct views did not share enough matching print. Turn more slowly and keep the print in focus.")
        return
    for number, (pixels, sources, metadata) in enumerate(
            sorted(pieces, key=lambda item: -item[0].shape[1]), 1):
        key = f"partial_label_{number}"
        result.images[key] = pixels
        result.images.update(sources)
        sections.append({"image": key, **metadata})
    count = sum(len(s["sources"]) for s in sections)
    note = f"Joined {count} overlapping stills."
    if len(sections) > 1:
        note += f" Kept {len(sections)} sections separate where print could not be matched."
    info.update(status="stitched", reason=note)

