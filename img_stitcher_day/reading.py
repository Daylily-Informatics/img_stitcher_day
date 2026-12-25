"""Offline label readings. Coordinates always refer to the unmodified evidence."""
from __future__ import annotations

from base64 import b64encode
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.metadata import version
import re

import numpy as np

from .models import Frame, Image, Observation, Reconstruction, Region


@dataclass(frozen=True)
class _Surface:
    key: str
    image: Image
    frame: int | None = None
    time_ms: int | None = None
    seam: int | None = None
    tube_view: bool = False

    def regions(self, points, *, quarter_turn: bool = False) -> list[Region]:
        """Unroll a detector box into one or two half-open source rectangles."""
        height, width = self.image.shape[:2]
        xy = np.asarray(points, dtype=float)
        if quarter_turn:
            # Inverse of np.rot90: map detector pixels back before clipping.
            xy = np.column_stack((width - 1 - xy[:, 1], xy[:, 0]))
        left, top = np.floor(xy.min(axis=0)).astype(int).tolist()
        right, bottom = np.floor(xy.max(axis=0)).astype(int).tolist()
        left, top = max(0, left), max(0, top)
        right, bottom = min(width, right + 1), min(height, bottom + 1)
        if right <= left or bottom <= top:
            return []
        if self.seam is None:
            spans = [(left, right)]
        elif left < self.seam < right:
            # Only retain reads which straddle the original wrap boundary.
            spans = [(width - self.seam + left, width), (0, right - self.seam)]
        else:
            return []
        return [
            Region(self.key, (x, top, end - x, bottom - top), self.frame, self.time_ms)
            for x, end in spans
        ]


def _surfaces(
    result: Reconstruction, cap: Frame | None, closed: bool
) -> Iterator[_Surface]:
    if result.panorama is not None:
        yield _Surface("panorama", result.panorama)
        if closed:
            # Do not join the ends of an incomplete turn.
            shift = result.panorama.shape[1] // 2
            yield _Surface("panorama", np.roll(result.panorama, shift, axis=1), seam=shift)
    for view in (*result.views, *result.label_views):
        yield _Surface(view.key, view.image, view.index, view.time_ms, tube_view=True)
    if cap is not None:
        yield _Surface("cap", cap.image, cap.index, cap.time_ms)


def _record(
    groups: dict, name: str, text: str, method: str, regions: list[Region],
    ordinal: int, score: float | None = None, *, symbology: str = "", raw: bytes = b"",
    rotation_ccw: int | None = None,
) -> None:
    """Coalesce exact repeats while retaining line order and each source region."""
    key = (name, text, symbology, raw)
    if key not in groups:
        details = {"occurrences": []}
        if name == "barcode":
            details.update(format=symbology, bytes_base64=b64encode(raw).decode("ascii"))
        groups[key] = Observation(name, text, "observed", method, confidence=score, details=details)
    item = groups[key]
    indices = []
    for region in regions:
        if region not in item.evidence:
            item.evidence.append(region)
        indices.append(item.evidence.index(region))
    item.details["occurrences"].append({
        "index": ordinal,
        "regions": indices,
        "confidence": score,
        "across_seam": len(regions) == 2,
        **({"rotation_ccw": rotation_ccw} if rotation_ccw is not None else {}),
    })


_IDENTIFIER = re.compile(
    r"\s*(barcode|(?:tube|sample|specimen|accession)\s*(?:id|number|no\.?|#)|id)"
    r"(?:\s*[:=#]\s*|\s+)([a-z0-9][a-z0-9._/-]*)\s*",
    flags=re.IGNORECASE,
)


def _beside_symbol(line: Region, code: Region) -> bool:
    """Look for a human-readable caption along the wide side of a 1D symbol."""
    if line.image != code.image:
        return False
    x, y, w, h = line.box
    bx, by, bw, bh = code.box
    if bh > bw:
        x, y, w, h = y, x, h, w
        bx, by, bw, bh = by, bx, bh, bw
    overlap = min(x + w, bx + bw) - max(x, bx)
    distance = max(by - (y + h), y - (by + bh))
    return overlap >= w / 2 and -h / 2 <= distance <= 2 * h


def label_conflicts(observations: list[Observation]) -> list[Observation]:
    """Flag competing readings for review without choosing a canonical ID."""
    codes = [o for o in observations if o.name == "barcode" and o.status == "observed"]
    references = defaultdict(list)
    for line in observations:
        if line.name != "ocr_line" or line.status != "observed" or not line.value:
            continue
        match = _IDENTIFIER.fullmatch(line.value)
        if match:
            field = re.sub(r"\s+", "", match[1]).casefold()
            references[field].append((match[2], line))
        elif re.fullmatch(r"[A-Za-z0-9._-]{4,}", line.value.strip()):
            # Text elsewhere on a label can be unrelated (dates, lots, capacities).
            if any(_beside_symbol(a, b) for a in line.evidence for c in codes for b in c.evidence):
                references["caption"].append((line.value.strip(), line))

    conflicts = []
    payloads = list(dict.fromkeys(code.value for code in codes))
    for field, entries in references.items():
        printed = list(dict.fromkeys(text for text, _ in entries))
        if field == "caption" and len(payloads) > 1:
            # Multiple labels on the same tube can legitimately encode different IDs.
            entries = [(text, o) for text, o in entries if text not in payloads]
            printed = list(dict.fromkeys(text for text, _ in entries))
        disputed = bool(payloads) and any(text not in payloads for text in printed)
        if not disputed and len(printed) < 2:
            continue
        relevant = [o for _, o in entries] + (codes if disputed else [])
        conflicts.append(Observation(
            "label_conflict", None, "conflict", "identifier comparison",
            evidence=[r for o in relevant for r in o.evidence],
            reason=("Printed and encoded identifiers differ. Review the source views."
                    if disputed else "Competing printed readings. Review the source views."),
            details={"field": field, "printed": printed, "barcode_values": payloads},
        ))
    return conflicts


class LabelReadError(RuntimeError):
    """A local reader failed. Successful observations remain available."""

    def __init__(self, errors: dict[str, str], observations: list[Observation]):
        self.errors = errors
        self.observations = observations
        super().__init__(" ".join(errors.values()))


def _ocr_inputs(surfaces: Iterator[_Surface]) -> Iterator[tuple[_Surface, Image, int]]:
    """Mixed print may run both across and along the tube axis."""
    for source in surfaces:
        yield source, source.image, 0
        if source.tube_view and source.image.shape[0] > source.image.shape[1]:
            yield source, np.ascontiguousarray(np.rot90(source.image)), 90


def _read_lines(
    surfaces: Iterator[_Surface], method: str, groups: dict, unresolved: list[Observation],
) -> None:
    from rapidocr_onnxruntime import RapidOCR

    engine = RapidOCR()
    # Request all detected spans so unreadable boxes remain available for review.
    # Use the engine's own configured acceptance score, including for seam reads.
    text_score = engine.text_score
    for source, pixels, rotation in _ocr_inputs(surfaces):
        lines, _ = engine(pixels, text_score=0.0)
        for i, (points, text, score) in enumerate(lines or ()):
            regions = source.regions(points, quarter_turn=rotation == 90)
            if not regions:
                continue
            if not text.strip() or float(score) < text_score:
                unresolved.append(Observation(
                    "ocr_line", None, "unknown", method, regions, float(score),
                    reason="Unreadable text region.",
                    details={"candidate": text, "index": i, "rotation_ccw": rotation},
                ))
                continue
            _record(groups, "ocr_line", text, method, regions, i, float(score),
                    rotation_ccw=rotation)


def _read_codes(
    surfaces: Iterator[_Surface], method: str, groups: dict, unresolved: list[Observation],
) -> None:
    import zxingcpp

    for source in surfaces:
        for i, code in enumerate(zxingcpp.read_barcodes(source.image)):
            p = code.position
            points = [p.top_left, p.top_right, p.bottom_right, p.bottom_left]
            regions = source.regions([(pt.x, pt.y) for pt in points])
            if regions:
                _record(groups, "barcode", code.text, method, regions, i,
                        symbology=str(code.format), raw=code.bytes)


def read_label(
    reconstruction: Reconstruction, cap: Frame | None = None, *, closed: bool = False,
    errors: dict[str, str] | None = None,
) -> list[Observation]:
    """Run the packaged RapidOCR models and ZXing offline on the available views.

    Pass closed=True only when the two panorama edges are physically adjacent.
    A line's confidence is the first observation's engine score. Each occurrence
    records the original per-image index and score, including repeat readings.

    If supplied, errors receives sanitized failures keyed by 'ocr' or 'barcode'.
    Otherwise a failed engine raises LabelReadError after both have finished.
    Unreadable markings alone are ordinary unknowns, not engine failures.
    """
    groups: dict[tuple, Observation] = {}
    unresolved: list[Observation] = []
    failures: dict[str, str] = {}
    for channel, name, package, reader, no_read in [
        ("ocr", "ocr_line", "rapidocr-onnxruntime", _read_lines, "No text regions detected."),
        ("barcode", "barcode", "zxing-cpp", _read_codes, "No barcode decoded."),
    ]:
        # Isolate imports, native initialization and inference per channel. Native
        # exceptions can include sensitive source content, so never forward them.
        method = package
        try:
            method = f"{package} {version(package)}"
            reader(_surfaces(reconstruction, cap, closed), method, groups, unresolved)
        except ImportError:
            failures[channel] = f"Install {package} and its native dependencies."
        except Exception:
            failures[channel] = f"{method} failed during initialization or local reading."

        if channel in failures:
            unresolved.append(Observation(
                name, None, "unknown", method, reason=failures[channel],
                details={"engine_error": True},
            ))
        elif not any(o.name == name for o in groups.values()) and not any(
            o.name == name for o in unresolved
        ):
            unresolved.append(Observation(name, None, "unknown", method, reason=no_read))

    observations = [*groups.values(), *unresolved]
    observations.extend(label_conflicts(observations))
    if errors is not None:
        errors.update(failures)
    elif failures:
        raise LabelReadError(failures, observations)
    return observations
