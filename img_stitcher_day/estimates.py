"""Advisory estimates from upright source views, never from the stitched label.

Only an explicit tube profile can convert an apparent height to a volume.  A
profile describes the optics of a particular setup, not the identity of a sample.
All fractions along the image y-axis start at the top of a cap-to-base crop.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

import cv2
import numpy as np

from .models import Observation, Region, View


_METHOD = "tube-optics/1"
_COLORS = ("red", "orange", "yellow", "green", "blue", "purple", "pink")
_FAMILIES = {
    "K2 EDTA": r"\bK[ -]?2[ -]?EDTA\b",
    "K3 EDTA": r"\bK[ -]?3[ -]?EDTA\b",
    "sodium citrate": r"\bSODIUM\s+CITRATE\b",
    "lithium heparin": r"\b(?:LITHIUM|LI)[ -]+HEPARIN\b",
    "sodium heparin": r"\b(?:SODIUM|NA)[ -]+HEPARIN\b",
    "serum separator": r"\bSST\b|\bSERUM\s+SEPARATOR\b",
    "plasma separator": r"\bPST\b|\bPLASMA\s+SEPARATOR\b",
    "cell-free DNA collection": r"\b(?:CELL[- ]FREE DNA|CFDNA)\s+(?:BCT|COLLECTION)\b",
    "no additive": r"\bNO ADDITIVE\b",
    "plain serum": r"\b(?:PLAIN SERUM|SERUM PLAIN)\b",
    "saliva collection": r"\bSALIVA (?:COLLECTION|COLLECTOR|KIT|TUBE)\b",
    "Mawi ISD-T-250": r"\bISD[ -]?T[ -]?250\b",
    "1.5 mL microtube": r"\b(?:1[.,]5\s*ML\s*MICRO(?:CENTRIFUGE)?\s*TUBE|MICRO(?:CENTRIFUGE)?\s*TUBE\s*1[.,]5\s*ML)\b",
}


def _number(value: object) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Tube profile requires finite numbers")
    return float(value)


def _vector(value: object, size: int) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"Expected an array of {size} numbers in tube profile")
    return tuple(_number(v) for v in value)


def _name(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Tube profile names must be nonempty strings")
    return value.strip()


def validate_profile(profile: dict | None) -> None:
    """Validate the optional configuration before opening a camera."""
    if profile is None:
        return
    required = {"name", "inner_top_fraction", "inner_bottom_fraction"}
    optional = {"calibration", "reference_ml", "reference_name", "cap_color",
                "aspect_range", "empty_reference_bgr"}
    if not isinstance(profile, dict) or not required <= profile.keys():
        raise ValueError("Profile needs name, inner_top_fraction and inner_bottom_fraction")
    if profile.keys() - required - optional:
        raise ValueError("Unknown tube profile field")
    _name(profile["name"])
    top = _number(profile["inner_top_fraction"])
    bottom = _number(profile["inner_bottom_fraction"])
    if not 0 <= top < bottom <= 1:
        raise ValueError("Require 0 <= inner_top_fraction < inner_bottom_fraction <= 1")
    if "cap_color" in profile or "aspect_range" in profile:
        if profile.get("cap_color") not in _COLORS:
            raise ValueError(f"cap_color must be one of {_COLORS}")
        low, high = _vector(profile.get("aspect_range"), 2)
        if not 0 < low < high:
            raise ValueError("aspect_range needs increasing positive height/width bounds")
    if "calibration" in profile:
        values = profile["calibration"]
        if not isinstance(values, list) or len(values) < 2:
            raise ValueError("calibration needs at least two [height_fraction, mL] knots")
        previous = (-1.0, -1.0)
        for point in values:
            x, y = _vector(point, 2)
            if not (previous[0] < x <= 1 and previous[1] < y and x >= 0 and y >= 0):
                raise ValueError("Calibration fractions and mL must increase strictly")
            previous = x, y
    if "reference_ml" in profile or "reference_name" in profile:
        _name(profile.get("reference_name"))
        if _number(profile.get("reference_ml")) <= 0 or "calibration" not in profile:
            raise ValueError("Fill percent requires a positive reference_ml and calibration")
    if "empty_reference_bgr" in profile:
        rows = profile["empty_reference_bgr"]
        if not isinstance(rows, list) or len(rows) != 3:
            raise ValueError("Supply three empty_reference_bgr triples")
        ref = np.array([_vector(row, 3) for row in rows])
        if ref.min() < 0 or ref.max() > 255 or np.ptp(ref, axis=0).max() < 32:
            raise ValueError("Empty reference requires visible background contrast and BGR 0..255")


def _region(view: View, top: int, bottom: int) -> Region:
    return Region(view.key, (0, top, view.image.shape[1], bottom - top), view.index, view.time_ms)


def _hue(h: np.ndarray) -> np.ndarray:
    # OpenCV 8-bit HSV uses half-degrees, with red on both sides of the seam.
    return np.digitize(h, [9, 20, 36, 88, 128, 153, 171]) % len(_COLORS)


@dataclass
class _Look:
    view: View
    cap: str | None
    cap_end: int | None
    aspect: float
    cap_shape: str | None
    base_shape: str | None
    body_color: str | None
    level: float | None = None
    liquid: str | None = None
    empty: bool = False
    obscured: bool = False
    region: Region | None = None


def _dominant(hsv: np.ndarray) -> str | None:
    hue, sat, val = cv2.split(hsv)
    chromatic = (sat >= 48) & (val >= 44)
    counts = np.bincount(_hue(hue[chromatic]), minlength=len(_COLORS))
    if counts.max() >= hue.size * 0.46:
        return _COLORS[int(counts.argmax())]
    return None


def _outline(gray: np.ndarray, top: float, bottom: float) -> float | None:
    """Estimate apparent width only where two opposed outer edges are visible."""
    h, w = gray.shape
    roi = gray[int(top*h):int(bottom*h)]
    edges = np.abs(cv2.Sobel(roi, cv2.CV_32F, 1, 0)) > 65
    rows = edges[:, :w//3].any(axis=1) & edges[:, -w//3:].any(axis=1)
    if rows.mean() < 0.5:
        return None
    mask = edges[rows]
    return float(np.median(w - mask.argmax(axis=1) - mask[:, ::-1].argmax(axis=1)))


def _exterior(view: View, hsv: np.ndarray) -> _Look:
    h, w = hsv.shape[:2]
    core = hsv[:, w//4:3*w//4]
    cap = _dominant(core[h//40:h//10])
    end = None
    if cap:
        same = (_hue(core[:, :, 0]) == _COLORS.index(cap)) & (core[:, :, 1] >= 48)
        rows = same.mean(axis=1) >= 0.4
        # A transition must persist beyond a small highlight or groove.
        span = max(3, h // 60)
        stop = np.flatnonzero(np.convolve(rows[:h//3], np.ones(span), "valid") == 0)
        stop = stop[stop >= h//14]
        if stop.size:
            end = int(stop[0])
    gray = cv2.cvtColor(view.image, cv2.COLOR_BGR2GRAY)
    top = _outline(gray, 0.04, 0.10)
    middle = _outline(gray, 0.33, 0.69)
    foot = _outline(gray, 0.95, 0.985)
    cap_shape = base = None
    if top and middle:
        cap_shape = "wider than body" if top > 1.10 * middle else "flush or narrow"
    if foot and middle:
        base = "narrowing" if foot < 0.88 * middle else "straight"
    return _Look(view, cap, end, h / w, cap_shape, base, _dominant(core[h//3:h//2]))


def _interior(look: _Look, hsv: np.ndarray, profile: dict | None,
              text_boxes: list[Region]) -> None:
    """Look for a shared liquid boundary across unobstructed vertical lanes.

    Restrict this optical estimate to visible color transitions. Clear fluid,
    neutral walls, opaque material and a blank label can be indistinguishable.
    """
    h, w = hsv.shape[:2]
    if profile:
        start = round(h * profile["inner_top_fraction"])
        end = round(h * profile["inner_bottom_fraction"])
    elif look.cap_end is not None:
        start, end = look.cap_end, h
    else:
        return
    height = end - start
    if height < 32:
        return
    look.region = _region(look.view, start, end)
    # Keep the curved heel and shoulder out of color measurements but preserve
    # the original span as the denominator of an apparent height fraction.
    margin = max(2, round(0.06 * height))
    y0, y1 = start + margin, end - margin
    x0, x1 = w//5, 4*w//5
    obscured = np.zeros((h, w), dtype=bool)
    for r in text_boxes:
        x, y, width, size = r.box
        obscured[max(0,y):y+size, max(0,x):x+width] = True
    body = hsv[y0:y1, x0:x1]
    window = obscured[y0:y1, x0:x1]
    _, sat, val = cv2.split(body)
    # Suppress narrow specular streaks and saturated white label fragments.
    blocked = window | ((val > 242) & (sat < 32))
    gray = cv2.cvtColor(look.view.image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 45, 120) > 0
    look.obscured = bool(window.any() or blocked.mean() > 0.12 or edges.mean() > 0.08)
    if profile and "empty_reference_bgr" in profile and not look.obscured:
        bgr = look.view.image[y0:y1, x0:x1]
        samples = [np.median(part, axis=(0, 1)) for part in np.array_split(bgr, 3)]
        look.empty = bool(np.max(np.abs(np.array(samples) - profile["empty_reference_bgr"])) <= 12)

    # A colored pool must reach the heel across several lanes. Demand a
    # localized near-horizontal transition, not just a dark horizontal rule.
    chroma = (sat >= 65) & (val >= 28) & ~blocked
    lanes = np.array_split(np.arange(body.shape[1]), 7)
    levels: list[int] = []
    colors: list[str] = []
    band = max(3, len(body)//18)
    for lane in lanes:
        fill = chroma[:, lane].mean(axis=1) >= 0.6
        if fill[-band:].mean() < 0.75:
            continue
        # Find the first row in a sustained run that extends to the bottom.
        score = np.cumsum(np.where(fill[::-1], 1, -3))
        pos = len(fill) - 1 - int(np.argmax(score))
        if pos < band or pos + band > len(fill) or fill[pos:].mean() < 0.86:
            continue
        above = slice(pos - band, pos)
        below = slice(pos, pos + band)
        if fill[above].mean() > 0.12 or fill[below].mean() < 0.83:
            continue
        if blocked[above, lane].mean() > 0.10 or edges[above, lane].mean() > 0.15:
            continue
        if window[pos:, lane].any() or edges[pos+2:, lane].mean() > 0.11:
            continue
        # Distinguish a colored patch from a readable liquid surface.
        color = _dominant(body[pos:, lane])
        if color is not None:
            colors.append(color)
            levels.append(pos)
    if len(levels) < 3:
        # A colored patch beneath a label can indicate presence even when
        # its upper surface is hidden. No extrapolation through the label.
        heel = body[-2*band:]
        if (window.any() and not window[-2*band:].any()
                and edges[-2*band:].mean() < 0.06
                and chroma[-2*band:].mean() > 0.72):
            look.liquid = _dominant(heel)
            look.empty = False
            look.region = _region(look.view, y1 - 2*band, end)
        return
    median = float(np.median(levels))
    agreeing = [c for c, y in zip(colors, levels) if abs(y - median) <= height * 0.035]
    if len(agreeing) < 3 or len(set(agreeing)) != 1:
        return
    look.level = (end - y0 - median) / height
    look.liquid = agreeing[0]
    look.empty = False
    look.region = _region(look.view, max(start, y0 + int(median) - band), end)


def _family(looks: list[_Look], lines: list[Observation], profile: dict | None,
            match: bool | None) -> Observation:
    matches: dict[str, list[Region]] = {}
    for line in lines:
        for family, pattern in _FAMILIES.items():
            if re.search(pattern, line.value, flags=re.IGNORECASE):
                matches.setdefault(family, []).extend(line.evidence)
    evidence = [r for found in matches.values() for r in found]
    evidence.extend(_region(s.view, 0, s.view.image.shape[0]) for s in looks)
    # Count distinct OCR lines as evidence locations only. Multiple reads of
    # one label do not independently corroborate a visual classification.
    features = [
        {"image": s.view.key, "cap_color": s.cap, "cap_shape": s.cap_shape,
         "base": s.base_shape, "body_color": s.body_color,
         "height_to_width": round(s.aspect, 3)}
        for s in looks
    ]
    candidates = sorted(matches, key=lambda f: -len(set(matches[f])))
    details = {"appearance": features, "printed_families": candidates, "profile_match": match}
    product_regions = [region for line in lines
                       if re.search(r"\b(?:BD[®\s-]*)?Vacutainer\b", line.value, re.IGNORECASE)
                       for region in line.evidence]
    if product_regions:
        details["printed_product"] = "Vacutainer"
        evidence.extend(product_regions)
    if profile:
        details["profile"] = profile["name"]
    if len(candidates) > 1:
        return Observation("tube_type", None, "conflict", _METHOD, evidence,
                           reason="Multiple printed tube families require review", details=details)
    if candidates:
        return Observation("tube_type", candidates[0], "estimated", _METHOD, evidence,
                           reason="Printed product cue, independent of contents", details=details)
    if match:
        return Observation("tube_type", profile["name"], "estimated", _METHOD, evidence,
                           reason="Selected profile matches cap color and crop proportions",
                           details=details)
    if product_regions:
        return Observation("tube_type", "Vacutainer", "estimated", _METHOD, evidence,
                           reason="Printed product name only. Additive and contents unconfirmed.",
                           details=details)
    return Observation("tube_type", None, "unknown", _METHOD, evidence,
                       reason="No distinctive product text or matched visual profile", details=details)


def _amount(looks: list[_Look], profile: dict | None,
            match: bool | None) -> list[Observation]:
    wet = [s for s in looks if s.liquid]
    dry = [s for s in looks if s.empty]
    levels = [s.level for s in wet if s.level is not None]
    evidence = [s.region for s in looks if s.region]
    details = {"color_cues": sorted({s.liquid for s in wet}),
               "view_count": len(looks), "level_views": len(levels)}
    if profile:
        details["profile"] = profile["name"]
    if match is False:
        contents = Observation("contents", None, "unknown", _METHOD, evidence,
                               reason="Selected tube geometry is inconsistent with the view",
                               details=details)
    elif wet and dry:
        contents = Observation("contents", None, "conflict", _METHOD, evidence,
                               reason="Empty reference and liquid cues disagree", details=details)
    elif wet:
        contents = Observation("contents", "present", "estimated", _METHOD,
                               [s.region for s in wet],
                               reason="Visible color at the base. Additives can resemble contents",
                               details=details)
    elif dry:
        contents = Observation("contents", "empty", "estimated", _METHOD,
                               [s.region for s in dry],
                               reason="Matches empty reference. Clear liquid may be indistinguishable",
                               details=details)
    else:
        contents = Observation("contents", None, "unknown", _METHOD, evidence,
                               reason="No visible liquid cue or matching empty reference",
                               details=details)

    values = [contents]

    def unresolved(reason: str) -> list[Observation]:
        keys = ("fill_height_fraction", "fill_ml", "fill_percent")
        return values + [
            Observation(key, None, "unknown", _METHOD, evidence, reason=reason)
            for key in keys[len(values) - 1:]
        ]

    if match is False:
        return unresolved("View does not support the selected profile")
    if not levels or dry:
        return unresolved("No unambiguous liquid surface")
    spread = max(levels) - min(levels)
    if spread > 0.08:
        return unresolved("Inconsistent liquid levels across views")
    level = float(np.median(levels))
    sources = [s.region for s in wet if s.level is not None]
    reference = (f"{profile['name']} inner column" if profile else
                 "visible body below cap to base, including heel")
    height = Observation(
        "fill_height_fraction", round(level, 4), "estimated", _METHOD, sources,
        unit="fraction", reference=reference,
        reason="Apparent height only. Tilt and the heel can bias the estimate",
        details={"observed_range": [round(min(levels), 4), round(max(levels), 4)],
                 "level_views": len(levels)},
    )
    values.append(height)
    if not profile or "calibration" not in profile:
        return unresolved("No calibrated height-to-volume curve")
    xs, ys = zip(*profile["calibration"])
    if min(levels) < xs[0] or max(levels) > xs[-1]:
        return unresolved("Outside the calibrated range")
    ml = float(np.interp(level, xs, ys))
    volume = Observation("fill_ml", ml, "estimated", _METHOD, sources, unit="mL",
                         reference=profile["name"], reason="Interpolated from visible height",
                         details={"observed_range_ml": [
                             float(np.interp(v, xs, ys)) for v in (min(levels), max(levels))
                         ]})
    values.append(volume)
    if "reference_ml" not in profile:
        return unresolved("No specified volume reference")
    pct = Observation(
        "fill_percent", round(100 * ml / profile["reference_ml"], 2), "estimated",
        _METHOD, sources, unit="%", reference=profile["reference_name"],
        reason="Derived from the calibrated volume estimate",
        details={"reference_ml": profile["reference_ml"]},
    )
    return [contents, height, volume, pct]


def _specimen(contents: Observation, lines: list[Observation]) -> Observation:
    if contents.value == "empty":
        return Observation("specimen_type", None, "not_applicable", _METHOD,
                           contents.evidence, reason="Estimated empty")
    # Require an explicit specimen field or standalone specimen wording.
    # Product names (e.g. 'serum separator') must never populate this field.
    labels: dict[str, list[Region]] = {}
    for line in lines:
        match = re.fullmatch(
            r"(?:(?:SPECIMEN|SAMPLE|MATERIAL)(?: TYPE)?\s*[:=-]?\s*)?"
            r"(WHOLE BLOOD|BLOOD|SERUM|PLASMA|URINE|SALIVA|BUCCAL SWAB)",
            line.value.strip(), re.IGNORECASE,
        )
        if match:
            labels.setdefault(match[1].lower(), []).extend(line.evidence)
    evidence = contents.evidence + [r for found in labels.values() for r in found]
    colors = contents.details["color_cues"]
    detail = {"label_cues": sorted(labels), "visible_colors": colors}
    if contents.value != "present":
        reason = "Contents not established"
    elif len(labels) != 1:
        reason = "No unique specimen wording. Appearance alone cannot establish specimen type"
    elif len(colors) != 1:
        reason = "Conflicting visible colors"
    else:
        label = next(iter(labels))
        if label in {"whole blood", "blood"} and colors[0] == "red":
            return Observation("specimen_type", label, "estimated", _METHOD, evidence,
                               reason="Printed specimen wording and red appearance agree",
                               details=detail)
        if label in {"serum", "plasma", "urine", "saliva"} and colors[0] in {"yellow", "orange"}:
            return Observation("specimen_type", label, "estimated", _METHOD, evidence,
                               reason="Label-based suggestion. Appearance cannot distinguish fluids",
                               details=detail)
        reason = "No supported match between label and appearance"
    return Observation("specimen_type", None, "unknown", _METHOD, evidence,
                       reason=reason, details=detail)


def estimate(views: list[View], readings: list[Observation],
             profile: dict | None = None) -> list[Observation]:
    """Estimate tube and liquid attributes, retaining source regions for review.

    The caller may explicitly supply a named calibration profile.  Cap-color
    plus aspect bounds, if declared, must match before any calibration is used.
    An unresolved or hidden quantity is null, not a numeric zero.
    """
    validate_profile(profile)
    lines = [o for o in readings if o.name == "ocr_line" and o.status == "observed"
             and isinstance(o.value, str)]
    regions = [r for o in readings if o.name in {"ocr_line", "barcode"} for r in o.evidence]
    looks: list[_Look] = []
    for view in views:
        h, w = view.image.shape[:2]
        if h < 72 or w < 20 or h <= w:
            continue
        hsv = cv2.cvtColor(view.image, cv2.COLOR_BGR2HSV)
        look = _exterior(view, hsv)
        _interior(look, hsv, profile, [r for r in regions if r.image == view.key])
        looks.append(look)
    match = None
    if profile and "cap_color" in profile:
        low, high = profile["aspect_range"]
        caps = {s.cap for s in looks if s.cap}
        match = (caps == {profile["cap_color"]}
                 and low <= float(np.median([s.aspect for s in looks])) <= high)
    amounts = _amount(looks, profile, match)
    return [_family(looks, lines, profile, match), *amounts, _specimen(amounts[0], lines)]
