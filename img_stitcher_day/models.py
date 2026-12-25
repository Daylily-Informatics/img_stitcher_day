"""Public records. Images are BGR uint8. Rectangles are (x, y, width, height) in pixels."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]
Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Frame:
    index: int
    time_ms: int | None  # None only for a separately supplied cap still
    image: Image


@dataclass(frozen=True)
class View:
    """An upright cap-to-base crop. Index and time refer to the original frame."""
    index: int
    time_ms: int | None
    image: Image
    source_box: Box

    @property
    def key(self) -> str:
        return f"view_{self.index}"


@dataclass(frozen=True)
class TubeStill(View):
    """Native crop with the measured sidewall axis in crop coordinates."""
    center: float
    slope: float
    radius: float


@dataclass(frozen=True)
class LabelView(View):
    """One visible cap and printed side. The base and liquid may be hidden."""
    cap_box: Box
    color: str

    @property
    def key(self) -> str:
        return f"label_{self.index}"


@dataclass(frozen=True)
class Region:
    """Pixel coordinates in a named evidence image, never a path."""
    image: str
    box: Box
    frame: int | None = None
    time_ms: int | None = None


@dataclass(frozen=True)
class Observation:
    name: str
    value: Any  # JSON value, including null when unresolved
    status: Literal["observed", "estimated", "unknown", "not_applicable", "conflict"]
    method: str
    evidence: list[Region] = field(default_factory=list)
    confidence: float | None = None  # 0..1, only when reported
    reason: str | None = None
    unit: str | None = None
    reference: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Patch:
    """A rectangle in the panorama and the region it came from."""
    box: Box
    source: Region
    frame_box: Box  # bounds of the unwarped source crop in the original frame


@dataclass
class Progress:
    coverage: float  # unique readable area, fraction 0..1
    cue: str
    complete: bool = False  # sidewall only
    lost: bool = False  # identity no longer trustworthy, terminate attempt
    box: Box | None = None
    gaps: list[tuple[float, float]] = field(default_factory=list)  # degrees
    preview: Image | None = None
    seam: bool = False


@dataclass
class Reconstruction:
    panorama: Image | None
    views: list[View]  # representative side views, separate from patch sources
    patches: list[Patch]
    images: dict[str, Image]  # all patch source crops keyed by Region.image
    label_views: list[LabelView] = field(default_factory=list)
    stills: list[TubeStill | LabelView] = field(default_factory=list)
    partial_label: dict | None = None

