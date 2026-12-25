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
from .sampling import StillSampler
from .sources import Recorder
from .vision import Tracker, photo_view


def _image(image: Image):
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or not image.size):
        raise ValueError("Supply a nonempty BGR uint8 image.")


class Session:
    """One attempt, one source and one tube. Call cancel to discard or use a context.

    submit() is ordered and single-writer. The caller owns its camera and must
    release it when the state leaves armed/recording/awaiting_cap, before result().
    """

    def __init__(self, *, marked_cap: bool = False, retain_video: bool = False,
                 review_recording: bool = False, profile: dict | None = None,
                 mode: str = "video", auto_start: bool = False, absence_seconds: float = 4.0):
        validate_profile(profile)
        if mode not in ("video", "stills"):
            raise ValueError("Choose video or stills capture.")
        if mode == "video" and (auto_start or absence_seconds != 4.0):
            raise ValueError("Automatic start and absence timing require stills mode.")
        if mode == "stills" and retain_video:
            raise ValueError("Still capture cannot retain a video.")
        self.mode = mode
        self._sampler = StillSampler(auto_start, absence_seconds) if mode == "stills" else None
        self._profile = deepcopy(profile)
        self._marked = marked_cap
        self._retain = retain_video
        self._review_recording = review_recording
        self._tracker = Tracker(sparse=self._sampler is not None)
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
        """Recorded video frames or retained side stills, excluding idle probes."""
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
        if self._sampler and self._sampler.auto_start:
            self._state = "armed"
            self._progress = replace(self._progress, cue="Waiting for one upright tube inside the guide.")
        else:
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
        if self._sampler is None and (self._source == "camera" or self._retain):
            if self._recorder is None:
                self._scratch = TemporaryDirectory(prefix="tube-video-")
                self._recording = Path(self._scratch.name) / "capture.mp4"
                self._recorder = Recorder(self._recording, frame, self._fps)
            self._recorder.write(frame)
        self._last = elapsed
        self._count += 1
        return frame

    def submit(self, image: Image, time_ms: int, *, guide: Box | None = None) -> Progress:
        """Submit the current feed frame. Only detected stills advance the still count."""
        if self._state not in {"armed", "recording"}:
            raise RuntimeError(f"Cannot submit a side view while {self._state}.")
        try:
            sampler = self._sampler
            if sampler is None:
                frame = self._frame(image, time_ms)
                self._progress = self._tracker.update(frame, guide=guide)
            else:
                _image(image)
                due = sampler.due(image, time_ms)
                if self._origin is not None:
                    self._last = time_ms - self._origin
                if not due:
                    return self.progress
                if sampler.expired(time_ms):
                    sampler.stop_reason = "absent"
                    self.stop(f"Tube absent for {sampler.absence_ms/1000:g} s")
                    return self.progress
                sight = sampler.probe(image, time_ms, guide)
                if sight is None:
                    self._progress = replace(self.progress, box=None, cue=sampler.missing_cue(time_ms))
                    return self.progress
                if self._state == "armed":
                    self._state = "recording"
                    self._started = timestamp()
                if self._origin is None:
                    self._origin = time_ms
                    self._last = 0
                frame = Frame(self._count, self._last, image)
                self._progress = self._tracker.update(frame, guide=guide, sight=sight)
                if self._progress.lost:
                    sampler.stop_reason = "identity_changed"
                    self.stop(self._progress.cue)
                    return self.progress
                sampler.keep(frame, sight.box, save_pixels=self._source == "camera")
                self._count += 1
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
            if time_ms is None or self._sampler is not None:
                if time_ms is not None:
                    if type(time_ms) is not int or time_ms <= self._origin + self._last:
                        raise ValueError("Supply a cap time after the last side view.")
                    time_ms -= self._origin
                self._cap = Frame(self._count, time_ms, image.copy())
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
        if self._sampler:
            self._sampler.stop_reason = "complete"
        self._state = "complete"
        self._reason = "Required views captured. Review the source evidence."
        self._progress = replace(self._progress, cue=self._reason, complete=True)

    def stop(self, reason: str = "Operator stopped") -> None:
        if self._state == "armed":
            self.cancel()
            return
        if self._state not in {"recording", "awaiting_cap"}:
            return
        missing = "marked top view missing" if self._state == "awaiting_cap" else self._progress.cue
        if self._sampler and self._sampler.stop_reason == "absent":
            missing = "Sidewall incomplete. Review the available stills."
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
        """After camera stop, save stills or video independently of review and OCR."""
        samples = self._sampler.folder if self._sampler else None
        if self.state not in {"complete", "incomplete"} or (self._recording is None and samples is None):
            raise RuntimeError("Stop a session with available camera media before saving.")
        if self._saved_capture is not None:
            raise RuntimeError(f"Capture already saved to {self._saved_capture.directory}")
        reconstruction = self._reconstruct()
        self._saved_capture = _save_capture(
            directory, self.attempt, self._recording, self._images(reconstruction), images, on_frame,
            samples=samples,
            context={"attempt": self.attempt, "frames": self._count, "state": self.state,
                     "mode": self.mode, "stills": self._sampler.metadata() if self._sampler else None,
                     "partial_label": reconstruction.partial_label,
                     "seam_matched": self._progress.seam, "missing_degrees": self._progress.gaps,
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
            "mode": "photo" if self._source == "photo" else self.mode,
            "stills": self._sampler.metadata() if self._sampler else None,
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
            if self._sampler:
                self._sampler.close()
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

