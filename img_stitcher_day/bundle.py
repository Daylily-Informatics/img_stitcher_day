"""Attempt-scoped review and portable local evidence. No implicit uploads."""
from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2

from .models import Image, Observation, Patch, Progress


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Result:
    attempt: str
    state: str
    reason: str
    source: str
    started_at: str
    progress: Progress
    images: dict[str, Image]
    observations: list[Observation]
    errors: dict[str, str]
    patches: list[Patch]
    metadata: dict
    _video: Path | None = field(default=None, repr=False)
    _include_recording: bool = field(default=False, repr=False)
    corrections: dict[int, str] = field(default_factory=dict, init=False)
    _history: list[dict] = field(default_factory=list, init=False)
    _accepted: bool = field(default=False, init=False)
    _discarded: bool = field(default=False, init=False)

    def _reviewable(self):
        if self._discarded:
            raise RuntimeError("This attempt was discarded.")
        if self._accepted:
            raise RuntimeError("This result was already accepted.")

    @property
    def has_recording(self) -> bool:
        return self._video is not None and not self._discarded

    @property
    def include_recording(self) -> bool:
        return self.has_recording and self._include_recording

    def set_include_recording(self, include: bool) -> None:
        """Choose whether to keep the temporary recording in the next export."""
        self._reviewable()
        if type(include) is not bool:
            raise TypeError("Select or clear the recording option.")
        if include and not self.has_recording:
            raise ValueError("There is no recording to include.")
        self._include_recording = include

    def correct(self, index: int, value: str) -> None:
        self._reviewable()
        if not 0 <= index < len(self.observations):
            raise IndexError("Select an existing observation.")
        if not isinstance(value, str):
            raise TypeError("Corrections must be text.")
        self.corrections[index] = value
        self._history.append({"observation_index": index, "text": value, "at": timestamp()})

    def manifest(self) -> dict:
        """JSON-ready metadata. Original observations are never replaced by edits."""
        if self._discarded:
            raise RuntimeError("This attempt was discarded.")
        return {
            "schema": "img_stitcher_day.capture/1",
            "attempt": self.attempt,
            "started_at": self.started_at,
            "source": self.source,
            "capture": {
                "state": self.state, "reason": self.reason,
                "sidewall_fraction": self.progress.coverage,
                "missing_degrees": self.progress.gaps,
                "seam_matched": self.progress.seam,
                **self.metadata,
            },
            "images": {key: key + ".png" for key in self.images},
            "recording": "capture.mp4" if self.include_recording else None,
            "patches": [asdict(p) for p in self.patches],
            "observations": [asdict(o) for o in self.observations],
            "analysis_errors": dict(self.errors),
            "review": {"accepted": self._accepted, "corrections": list(self._history)},
        }

    def accept(self, directory: Path) -> Path:
        """A human accepts a complete capture for local use, without verifying identity."""
        if self.state != "complete":
            raise ValueError("Incomplete captures cannot be accepted.")
        return self._save(directory, accepted=True)

    def export(self, directory: Path) -> Path:
        """Save a draft, including an incomplete one, without asserting human review."""
        return self._save(directory, accepted=False)

    def _save(self, directory: Path, *, accepted: bool) -> Path:
        self._reviewable()
        root = Path(directory).expanduser()
        if not root.is_dir():
            raise NotADirectoryError("Choose an existing private output directory.")
        target = root / (self.attempt + ("-accepted" if accepted else "-draft"))
        if target.exists():
            raise FileExistsError("That attempt already exists in this location.")
        manifest = self.manifest()
        if accepted:
            manifest["review"].update(accepted=True, accepted_at=timestamp())
        with tempfile.TemporaryDirectory(prefix=".tube-", dir=root) as work:
            stage = Path(work) / "bundle"
            stage.mkdir(mode=0o700)
            for key, image in self.images.items():
                if not key or Path(key).name != key:
                    raise ValueError("Invalid evidence image key.")
                if not cv2.imwrite(str(stage / manifest["images"][key]), image):
                    raise OSError("Cannot save an evidence image.")
            if manifest["recording"] is not None:
                shutil.copyfile(self._video, stage / manifest["recording"])
            (stage / "result.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            stage.rename(target)
        self._accepted = accepted
        return target

