"""Blocking video, analysis and export operations for the desktop viewer."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from threading import Event, Lock

import cv2
from PySide6.QtCore import QThread, Signal

from .bundle import CaptureReceipt
from .estimates import validate_profile
from .models import Box, Image, Progress
from .session import Result, Session, inspect_photo
from .settings import CaptureSettings
from .sources import Source, load_photo

PreviewFrame = tuple[Image, Progress | None, bool, int, int]


class CaptureJob(QThread):
    stage_changed = Signal(str, str)
    frame_saved = Signal(int, int)

    def __init__(self, camera: int | None, video: Path | None, marked: bool,
                 retain: bool, profile: Path | None, photo: Path | None = None,
                 settings: CaptureSettings | None = None, *, mode: str = "video",
                 auto_start: bool = False, absence_seconds: float = 4.0):
        super().__init__()
        self.camera = camera
        self.video = video
        self.photo = photo
        self.marked = marked
        self.retain = retain
        self.profile = profile
        self.settings = settings
        self.mode = mode
        self.auto_start = auto_start
        self.absence_seconds = absence_seconds
        self.ended_without_tube = False
        self.receipt: CaptureReceipt | None = None
        self.save_error = ""
        self._calibration: dict | None = None
        self._mac_camera: Source | None = None
        self.record_requested = Event()
        self.stop_requested = Event()
        self.discard_requested = Event()
        self.top_requested = Event()
        self.still: Path | None = None
        self.session: Session | None = None
        self.result: Result | None = None
        self.error = ""
        self._lock = Lock()
        self._latest: PreviewFrame | None = None
        self._guide: Box | None = None

    def set_guide(self, guide: Box):
        with self._lock:
            self._guide = guide

    def stop_capture(self, discard: bool):
        if discard:
            self.discard_requested.set()
        self.stop_requested.set()
        self.top_requested.set()  # release a pending request for a cap still

    def capture_top(self, still: Path | None):
        self.still = still
        self.top_requested.set()

    def take_preview(self) -> PreviewFrame | None:
        # A single slot prevents video frames piling up behind a busy GUI.
        with self._lock:
            item, self._latest = self._latest, None
            return item

    def _publish(self, image: Image, progress: Progress | None = None, top: bool = False):
        count = self.session.frame_count if self.session else 0
        elapsed = self.session.elapsed_ms if self.session else 0
        with self._lock:
            self._latest = image, progress, top, count, elapsed

    def _cap_from_still(self):
        assert self.session is not None
        cue = "Select a clear photo of the marked top of this same tube."
        while self.session.state == "awaiting_cap" and not self.stop_requested.is_set():
            self.stage_changed.emit("still", cue)
            self.top_requested.wait()
            self.top_requested.clear()
            if self.stop_requested.is_set():
                return
            if self.still is None:
                raise ValueError("A cap image is required.")
            image = cv2.imread(str(self.still), cv2.IMREAD_COLOR)
            if image is None:
                cue = "The selected cap image could not be decoded. Choose another image."
                continue
            status = self.session.capture_cap(image, None)
            cue = status.cue
            self._publish(image, status, True)

    def prepare(self):
        """Run on the GUI thread before transferring capture to the worker."""
        if self.camera is not None and self.settings is None:
            raise ValueError("Configure camera storage before opening the preview.")
        if self.mode == "stills" and self.retain:
            raise ValueError("A stills capture cannot include a video recording.")
        if self.profile is not None:
            profile = json.loads(self.profile.read_text(encoding="utf-8"))
            if not isinstance(profile, dict):
                raise ValueError("The selected tube profile must be a JSON object.")
            validate_profile(profile)
            self._calibration = profile
        if self.camera is not None and sys.platform == "darwin":
            # OpenCV can only run the AVFoundation permission dialog on the
            # main run loop. The worker owns all subsequent reads and release.
            self._mac_camera = Source(camera=self.camera)

    def _collect(self):
        profile = self._calibration
        if self.photo is not None:
            self.stage_changed.emit("analysis", "Reading the visible side only.")
            self.result = inspect_photo(load_photo(self.photo), profile=profile)
            return
        live = self.camera is not None
        if live and sys.platform == "darwin":
            if self._mac_camera is None:
                raise RuntimeError("Open the camera from the main window before capturing.")
            source, self._mac_camera = self._mac_camera, None
        else:
            source = Source(camera=self.camera, video=self.video)
        try:
            if live and self.auto_start:
                # The GUI commits the guide in source pixels from the first preview
                # frame, then signals record_requested. No unbounded frame can arm it.
                self.stage_changed.emit("aligning", "Setting the detection area from the camera guide…")
            elif live:
                self.stage_changed.emit("preview", "Fit the guide around one upright tube. "
                                        "Leave a little space around the cap, walls and base.")
            while not self.stop_requested.is_set():
                try:
                    pair = source.read()
                except Exception:
                    if self.session is None or self.session.state == "armed":
                        raise
                    self.session.stop("Camera read failed" if live else "Video read failed")
                    break
                if pair is None:
                    if self.session is None:
                        raise ValueError("The source did not provide a video frame.")
                    self.session.stop("Camera disconnected" if live else "End of clip")
                    break
                if self.stop_requested.is_set():
                    break
                frame, time_ms = pair
                if self.session is None:
                    if live and not self.record_requested.is_set():
                        self._publish(frame)
                        continue
                    self.session = Session(marked_cap=self.marked, retain_video=self.retain,
                                           review_recording=live and self.mode == "video",
                                           profile=profile, mode=self.mode,
                                           auto_start=self.auto_start, absence_seconds=self.absence_seconds)
                    self.session.start(source="camera" if live else "file", fps=source.fps)
                    if self.session.state == "armed":
                        self.stage_changed.emit("armed", "Waiting for one tube inside the guide."
                                                if live else "Looking for one tube in the video.")
                    elif self.mode == "stills":
                        self.stage_changed.emit("recording", "Rotate the tube slowly for clear stills.")
                if self.session.state == "awaiting_cap":
                    if not self.top_requested.is_set():
                        self._publish(frame, top=True)
                        continue
                    self.top_requested.clear()
                    status = self.session.capture_cap(frame, time_ms)
                    self._publish(frame, status, True)
                else:
                    with self._lock:
                        guide = self._guide
                    armed = self.session.state == "armed"
                    status = self.session.submit(frame, time_ms, guide=guide)
                    if ((armed and self.session.state == "recording") or
                            (self.mode == "video" and self.session.frame_count == 1)):
                        self.stage_changed.emit("recording", status.cue)
                    self._publish(frame, status)
                if self.session.state == "awaiting_cap":
                    if not live:
                        break
                    self.stage_changed.emit("top", status.cue)
                elif self.session.state not in {"armed", "recording"}:
                    break
        finally:
            source.close()
        if self.session is None or self.discard_requested.is_set():
            return
        if self.session.state == "awaiting_cap" and not live:
            self._cap_from_still()
        if self.discard_requested.is_set():
            return
        if self.session.state in {"armed", "recording", "awaiting_cap"}:
            self.session.stop()
        if self.session.state == "cancelled":
            self.ended_without_tube = True
            return
        cue = "Reading the label and estimating visible contents."
        if live and self.settings.output is not None and self.session.frame_count:
            content = "stills" if self.mode == "stills" else "video and images"
            self.stage_changed.emit("saving", f"Saving {content} to {self.settings.output}")
            try:
                self.receipt = self.session.save_capture(
                    self.settings.output, images=self.settings.images,
                    on_frame=lambda count: self.frame_saved.emit(count, self.session.frame_count),
                )
                cue = f"Saved to {self.receipt.directory}. {cue}"
            except Exception as exc:
                # Keep the session alive for an explicit retry from review.
                self.save_error = str(exc) or type(exc).__name__
                cue = "Automatic save failed. Keep this window open and retry from review."
        self.stage_changed.emit("analysis", cue)
        self.result = self.session.result()

    def run(self):
        try:
            self._collect()
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
            if self.receipt is not None:
                video = "video and " if self.receipt.video is not None else ""
                self.error += f" Saved {video}{self.receipt.image_count} images in {self.receipt.directory}."
        finally:
            if self.session is not None and (self.discard_requested.is_set() or self.error):
                try:
                    self.session.cancel()
                except Exception as exc:
                    self.error += f" Could not discard the recording. {exc}"


class ExportJob(QThread):
    def __init__(self, result: Result, directory: Path, *, video_only: bool = False):
        super().__init__()
        self.result = result
        self.directory = directory
        self.video_only = video_only
        self.path: Path | None = None
        self.error = ""

    def run(self):
        try:
            if self.video_only:
                self.path = self.result.save_video(self.directory)
                return
            save = self.result.accept if self.result.state == "complete" else self.result.export
            self.path = save(self.directory)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class RetrySaveJob(QThread):
    """Retry the same stopped capture in an explicitly selected folder."""

    def __init__(self, job: CaptureJob, directory: Path):
        super().__init__()
        self.job = job
        self.directory = directory
        self.error = ""

    def run(self):
        try:
            # An explicit save of temporary stills should keep the captured
            # regions. Temporary storage has no automatic image policy.
            images = ("frames" if self.job.mode == "stills" and self.job.settings.output is None
                      else self.job.settings.images)
            self.job.receipt = self.job.session.save_capture(
                self.directory, images=images)
            self.job.save_error = ""
        except Exception as exc:
            self.error = self.job.save_error = str(exc) or type(exc).__name__
