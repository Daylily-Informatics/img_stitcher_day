"""The local capture lifecycle shared by GUI, CLI and Python callers."""
from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
import numpy as np

from .bundle import CaptureReceipt, Result, _save_capture, timestamp
from .estimates import estimate, validate_profile
from .flatten import flatten_partial
from .models import Box, Frame, Image, Observation, Progress, Reconstruction, Region
from .reading import read_label
from .sources import Recorder
from .vision import Tracker, photo_view


def _image(image: Image):
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or not image.size):
        raise ValueError("Supply a nonempty BGR uint8 image.")


class Session:
    """One attempt, one source and one tube. Call cancel to discard or use a context.

    submit() is ordered and single-writer. The caller owns its camera and must
    release it when the state leaves recording/awaiting_cap, before result().
    """

    def __init__(self, *, marked_cap: bool = False, retain_video: bool = False,
                 review_recording: bool = False, profile: dict | None = None):
        validate_profile(profile)
        self._profile = deepcopy(profile)
        self._marked = marked_cap
        self._retain = retain_video
        self._review_recording = review_recording
        self._tracker = Tracker()
        self._reconstruction: Reconstruction | None = None
        self._saved_capture: CaptureReceipt | None = None
        self._guide: Box | None = None
        self._guide_changes: list[dict] = []
        self._cues: dict[str, int] = {}
        self._state = "new"
        self._reason = ""
        self._progress = Progress(0., "Center one upright tube.", gaps=[(0., 360.)])
        self._cap: Frame | None = None
        self._result: Result | None = None
        self._recorder: Recorder | None = None
        self._scratch: TemporaryDirectory | None = None
        self._recording: Path | None = None
        self._count = 0
        self._origin = None
        self._last = -1
        self._shape = None
        self._attempt = str(uuid4())

    @property
    def state(self) -> str:
        return self._state

    @property
    def attempt(self) -> str:
        return self._attempt

    @property
    def progress(self) -> Progress:
        return self._progress

    @property
    def frame_count(self) -> int:
        """Frames submitted, including views with no readable sidewall."""
        return self._count

    @property
    def elapsed_ms(self) -> int:
        """Time between the first and most recent submitted frames."""
        return self._last if self._count else 0

    def start(self, *, source: str = "frames", fps: float | None = None) -> None:
        if self._state != "new":
            raise RuntimeError("Retakes require a new Session.")
        if source not in {"frames", "camera", "file"}:
            raise ValueError("Source must be frames, camera or file.")
        if fps is not None and (not np.isfinite(fps) or fps <= 0):
            raise ValueError("Frame rate must be positive when supplied.")
        self._started = timestamp()
        self._source = source
        self._fps = fps
        self._state = "recording"

    def _frame(self, image: Image, time_ms: int) -> Frame:
        _image(image)
        if type(time_ms) is not int or time_ms < 0:
            raise ValueError("Supply a non-negative integer timestamp in milliseconds.")
        if self._origin is None:
            self._origin = time_ms
            self._shape = image.shape
        if self._shape != image.shape:
            raise ValueError("The capture dimensions changed. Start a fresh attempt.")
        elapsed = time_ms - self._origin
        if elapsed <= self._last:
            raise ValueError("Frame timestamps must increase in milliseconds.")
        frame = Frame(self._count, elapsed, image)
        # Existing files already contain the recording. Re-encode a silent
        # copy only when the caller requests a clip in the export.
        if self._source == "camera" or self._retain:
            if self._recorder is None:
                self._scratch = TemporaryDirectory(prefix="tube-video-")
                self._recording = Path(self._scratch.name) / "capture.mp4"
                self._recorder = Recorder(self._recording, frame, self._fps)
            self._recorder.write(frame)
        self._last = elapsed
        self._count += 1
        return frame

    def submit(self, image: Image, time_ms: int, *, guide: Box | None = None) -> Progress:
        """Guide detection in full-image pixels, preserving the entire recording."""
        if self._state != "recording":
            raise RuntimeError(f"Cannot submit a side view while {self._state}.")
        try:
            frame = self._frame(image, time_ms)
            self._progress = self._tracker.update(frame, guide=guide)
            cue = self._progress.cue
            self._cues[cue] = self._cues.get(cue, 0) + 1
            if guide != self._guide:
                self._guide = guide
                self._guide_changes.append({"frame": frame.index, "time_ms": frame.time_ms, "box": guide})
            if self._progress.lost:
                self.stop(self._progress.cue)
            elif self._progress.complete:
                if self._marked:
                    self._state = "awaiting_cap"
                    self._progress = replace(
                        self._progress, complete=False,
                        cue="Show the same tube’s marked cap from above. Center the print and capture it.",
                    )
                else:
                    self._finish()
        except Exception:
            self.cancel()
            raise
        return self.progress

    def capture_cap(self, image: Image, time_ms: int | None) -> Progress:
        """Operator-selected top view of the same tube. None means a separate still."""
        if self._state != "awaiting_cap":
            raise RuntimeError("A cap view was not requested for this attempt.")
        _image(image)
        h, w = image.shape[:2]
        center = image[h // 4: h - h // 4, w // 4: w - w // 4]
        gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
        if np.ptp(gray) < 30 or cv2.Laplacian(gray, cv2.CV_32F).var() < 28:
            self._progress = replace(self._progress, cue="Center and refocus the cap markings. Try again.")
            return self.progress
        try:
            if time_ms is None:
                self._cap = Frame(self._count, None, image.copy())
            else:
                self._cap = self._frame(image.copy(), time_ms)
            self._finish()
        except Exception:
            self.cancel()
            raise
        return self.progress

    def _close_recording(self):
        if self._recorder is not None:
            recorder, self._recorder = self._recorder, None
            recorder.close()
        if not (self._retain or self._review_recording) and self._scratch:
            self._scratch.cleanup()
            self._scratch = self._recording = None

    def _finish(self):
        self._close_recording()
        self._state = "complete"
        self._reason = "Required views captured. Review the source evidence."
        self._progress = replace(self._progress, cue=self._reason, complete=True)

    def stop(self, reason: str = "Operator stopped") -> None:
        if self._state not in {"recording", "awaiting_cap"}:
            return
        missing = "marked top view missing" if self._state == "awaiting_cap" else self._progress.cue
        self._reason = reason if reason == missing else f"{reason} — {missing}"
        self._state = "incomplete"
        self._progress = replace(self._progress, complete=False, cue=self._reason)
        self._close_recording()

    def _reconstruct(self) -> Reconstruction:
        if self._reconstruction is None:
            reconstruction = self._tracker.finish()
            if self.state == "incomplete" and not (
                    self._progress.seam and self._progress.coverage >= 1.):
                # This is a separate visual result. It cannot close the seam,
                # credit new angles, or qualify an incomplete scan for acceptance.
                try:
                    flatten_partial(reconstruction)
                except (cv2.error, np.linalg.LinAlgError) as exc:
                    reconstruction.partial_label = {
                        "status": "unavailable", "sections": [],
                        "reason": f"Still alignment failed ({type(exc).__name__}).",
                    }
            reconstruction.stills.clear()
            self._reconstruction = reconstruction
        return self._reconstruction

    def save_capture(self, directory: Path, *, images: str,
                     on_frame: Callable[[int], None] | None = None) -> CaptureReceipt:
        """After camera stop, save video and images independently of review and OCR."""
        if self.state not in {"complete", "incomplete"} or self._recording is None:
            raise RuntimeError("Stop a session with an available recording before saving.")
        if self._saved_capture is not None:
            raise RuntimeError(f"Capture already saved to {self._saved_capture.video.parent}")
        reconstruction = self._reconstruct()
        self._saved_capture = _save_capture(
            directory, self.attempt, self._recording, self._images(reconstruction), images, on_frame,
            context={"attempt": self.attempt, "frames": self._count, "state": self.state,
                     "partial_label": reconstruction.partial_label,
                     "reason": self._reason, "guide_changes": self._guide_changes,
                     "sidewall_fraction": self._progress.coverage, "frame_cues": self._cues},
        )
        return self._saved_capture

    def result(self) -> Result:
        """Analyze once after the source is closed. Failed channels stay explicit."""
        if self._state not in {"complete", "incomplete"}:
            raise RuntimeError("Stop capture before requesting a result.")
        if self._result is not None:
            return self._result
        return self._analyze(self._reconstruct())

    def _images(self, reconstruction: Reconstruction) -> dict[str, Image]:
        images = dict(reconstruction.images)
        if reconstruction.panorama is not None:
            images["panorama"] = reconstruction.panorama
        for view in (*reconstruction.views, *reconstruction.label_views):
            images[view.key] = view.image
        if self._cap is not None:
            images["cap"] = self._cap.image
        return images

    def _analyze(self, reconstruction: Reconstruction) -> Result:
        images = self._images(reconstruction)
        errors: dict[str, str] = {}
        if reconstruction.partial_label and reconstruction.partial_label["status"] == "unavailable":
            errors["partial_label"] = reconstruction.partial_label["reason"]
        observations = []
        labels = reconstruction.label_views
        if labels:
            observations.append(Observation(
                "cap_color", labels[0].color, "estimated", "cap and printed label geometry",
                [Region(v.key, v.cap_box, v.index, v.time_ms) for v in labels],
                reason="Visible cap color only. Review the source image.",
            ))
        if labels or reconstruction.views or reconstruction.panorama is not None:
            observations.extend(read_label(
                reconstruction, self._cap,
                closed=self._progress.seam and self._progress.coverage >= 1., errors=errors,
            ))
        else:
            errors["label"] = ("No isolated tube or printed label reached OCR. Place one tube "
                               "inside the guide with clear space above, below and on both sides.")
        try:
            observations.extend(estimate(reconstruction.views, observations, self._profile))
        except Exception as exc:
            errors["estimates"] = f"Estimation failed ({type(exc).__name__})."
        metadata = {
            "frames": self._count,
            "first_source_time_ms": self._origin,
            "last_elapsed_ms": self._last if self._count else None,
            "marked_cap": self._marked,
            "cap": None if self._cap is None else {
                "source": "still" if self._cap.time_ms is None else "stream",
                "time_ms": self._cap.time_ms,
            },
            "profile": self._profile,
            "guide_changes": self._guide_changes,
            "frame_cues": self._cues,
            "views": {v.key: {"frame": v.index, "time_ms": v.time_ms, "box": v.source_box}
                      for v in (*reconstruction.views, *labels)},
            "label_only_views": [v.key for v in labels],
            "partial_label": reconstruction.partial_label,
        }
        reason = self._reason
        if labels and not reconstruction.views and self.state == "incomplete":
            reason = f"Partial label only. No complete tube turn. {reason}"
        self._result = Result(
            self._attempt, self.state, reason, self._source, self._started,
            self.progress, images, observations, errors, reconstruction.patches,
            metadata, self._recording, _include_recording=self._retain,
        )
        return self._result

    def cancel(self) -> None:
        """Release temporary media. Never remove an exported bundle or the input."""
        try:
            self._close_recording()
        finally:
            if self._scratch:
                self._scratch.cleanup()
                self._scratch = None
            self._recording = None
            self._cap = None
            self._tracker = None
            self._reconstruction = None
            self._progress = Progress(0., "Cancelled")
            if self._result is not None:
                self._result._discarded = True
                self._result = None
            self._state = "cancelled"

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.cancel()


def inspect_photo(image: Image, *, profile: dict | None = None) -> Result:
    """Read one still. It can support estimates but can never prove 360° coverage."""
    _image(image)
    session = Session(profile=profile)
    session._source = "photo"
    session._started = timestamp()
    session._state = "incomplete"
    session._reason = "Single photo. Only the visible side is available."
    session._progress = Progress(0., session._reason, gaps=[(0., 360.)])
    return session._analyze(Reconstruction(None, [photo_view(image)], [], {}))

