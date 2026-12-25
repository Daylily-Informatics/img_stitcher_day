"""Time-based random sampling of the guided tube region. No video writer."""
from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from .bundle import _write_image
from .models import Box, Frame, Image
from .vision import Sight, locate_still


class StillSampler:
    """Retain a native crop only for a detected single subject.

    The RNG schedules probes in source time. Slow cameras get one opportunity
    per frame instead of skipping more frames to catch up with a clock.
    """
    def __init__(self, auto_start: bool, absence_seconds: float):
        if (type(absence_seconds) not in (int, float) or not math.isfinite(absence_seconds)
                or absence_seconds <= 0):
            raise ValueError("Absence duration must be a positive number of seconds.")
        self.auto_start = auto_start
        self.absence_ms = max(1, round(absence_seconds * 1000))
        self._random = Random()
        self._next = 0
        self._previous = -1
        self._shape = None
        self._source_index = -1
        self._missing_since: int | None = None
        self._candidate: Sight | None = None
        self._subject: deque[Sight] = deque(maxlen=5)
        self._hits = 0
        self._scratch: TemporaryDirectory | None = None
        self.samples: list[dict] = []
        self.stop_reason = "stopped"

    def due(self, image: Image, time_ms: int) -> bool:
        if type(time_ms) is not int or time_ms < 0 or time_ms <= self._previous:
            raise ValueError("Supply increasing non-negative integer milliseconds.")
        if self._shape is not None and image.shape != self._shape:
            raise ValueError("The capture dimensions changed. Start a fresh attempt.")
        self._shape = image.shape
        self._previous = time_ms
        self._source_index += 1
        return time_ms >= self._next or self.expired(time_ms)

    def expired(self, time_ms: int) -> bool:
        return (self._missing_since is not None
                and time_ms - self._missing_since >= self.absence_ms)

    def probe(self, image: Image, time_ms: int, guide: Box | None) -> Sight | None:
        self._next = time_ms + self._random.randint(75, 145)
        sight = locate_still(image, guide)
        if not self.samples:
            # Confirm location across probes before starting the absence
            # timer. A brief flash of cap color or a hand is not a tube.
            previous, self._candidate = self._candidate, sight
            if sight is None:
                self._hits = 0
                return None
            if previous is not None and _consistent(previous, sight):
                self._hits += 1
            else:
                self._hits = 1
            if self._hits < 3:
                return None
        if (sight is not None and self._subject
                and not any(_consistent(prior, sight) for prior in self._subject)):
            # A momentary cap-like mark, hand or different tube is not a
            # reading of this subject. Never pass it to tracking or storage.
            # The original tube can be recognized again during the grace period.
            sight = None
        if sight is not None:
            if sight.label is not None or not self._subject:
                self._subject.append(sight)
            self._missing_since = None
        elif self.samples and self._missing_since is None:
            self._missing_since = time_ms
        return sight

    def missing_cue(self, time_ms: int) -> str:
        if self._missing_since is None:
            return "Waiting for one upright tube inside the guide."
        remaining = self.absence_ms - (time_ms - self._missing_since)
        return f"Tube out of view. Returning to review in {remaining/1000:.1f} s."

    @property
    def folder(self) -> Path | None:
        return Path(self._scratch.name) if self._scratch is not None else None

    def keep(self, frame: Frame, box: Box, *, save_pixels: bool):
        record = {"frame": frame.index, "source_frame": self._source_index,
                  "time_ms": frame.time_ms, "source_time_ms": self._previous,
                  "box": tuple(map(int, box))}
        if save_pixels:
            if self._scratch is None:
                self._scratch = TemporaryDirectory(prefix="tube-stills-")
            x, y, w, h = box
            _write_image(self.folder / f"frame-{frame.index}.png", frame.image[y:y+h, x:x+w])
        self.samples.append(record)

    def metadata(self) -> dict:
        return {"auto_start": self.auto_start, "absence_seconds": self.absence_ms/1000,
                "stop_reason": self.stop_reason, "source_frames": self._source_index + 1,
                "samples": [dict(record) for record in self.samples]}

    def close(self):
        if self._scratch is not None:
            self._scratch.cleanup()
            self._scratch = None


def _consistent(a: Sight, b: Sight) -> bool:
    if a.label and b.label:
        if a.label.color != b.label.color:
            return False
        x, y, w, _ = a.label.cap
        u, v, width, _ = b.label.cap
    else:
        x, y, w, _ = a.box
        u, v, width, _ = b.box
    span = max(w, width)
    return abs(x-u) <= span and abs(y-v) <= span and min(width, w) >= .65*span

