"""Blocking video, analysis and export operations for the desktop viewer."""
from __future__ import annotations

import json
from pathlib import Path
from threading import Event, Lock

import cv2
from PySide6.QtCore import QThread, Signal

from .estimates import validate_profile
from .models import Image, Progress
from .session import Result, Session, inspect_photo
from .sources import Source, load_photo


class CaptureJob(QThread):
    stage_changed = Signal(str, str)

    def __init__(self, camera: int | None, video: Path | None, marked: bool,
                 retain: bool, profile: Path | None, photo: Path | None = None):
        super().__init__()
        self.camera = camera
        self.video = video
        self.photo = photo
        self.marked = marked
        self.retain = retain
        self.profile = profile
        self.record_requested = Event()
        self.stop_requested = Event()
        self.discard_requested = Event()
        self.top_requested = Event()
        self.still: Path | None = None
        self.session: Session | None = None
        self.result: Result | None = None
        self.error = ""
        self._lock = Lock()
        self._latest: tuple[Image, Progress | None, bool] | None = None

    def stop_capture(self, discard: bool):
        if discard:
            self.discard_requested.set()
        self.stop_requested.set()
        self.top_requested.set()  # release a pending request for a cap still

    def capture_top(self, still: Path | None):
        self.still = still
        self.top_requested.set()

    def take_preview(self) -> tuple[Image, Progress | None, bool] | None:
        # A single slot prevents video frames piling up behind a busy GUI.
        with self._lock:
            item, self._latest = self._latest, None
            return item

    def _publish(self, image: Image, progress: Progress | None = None, top: bool = False):
        with self._lock:
            self._latest = image, progress, top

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

    def _collect(self):
        profile = None
        if self.profile is not None:
            profile = json.loads(self.profile.read_text(encoding="utf-8"))
            if not isinstance(profile, dict):
                raise ValueError("The selected tube profile must be a JSON object.")
            validate_profile(profile)
        if self.photo is not None:
            self.stage_changed.emit("analysis", "Reading the visible side only.")
            self.result = inspect_photo(load_photo(self.photo), profile=profile)
            return
        live = self.camera is not None
        source = Source(camera=self.camera) if live else Source(video=self.video)
        try:
            if live:
                self.stage_changed.emit("preview", "Center one upright tube. Keep the cap and base in view.")
            while not self.stop_requested.is_set():
                try:
                    pair = source.read()
                except Exception:
                    if self.session is None:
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
                                           profile=profile)
                    self.session.start(source="camera" if live else "file", fps=source.fps)
                    self.stage_changed.emit("recording", "Rotate slowly. Hold the tube near its ends.")
                if self.session.state == "awaiting_cap":
                    if not self.top_requested.is_set():
                        self._publish(frame, top=True)
                        continue
                    self.top_requested.clear()
                    status = self.session.capture_cap(frame, time_ms)
                    self._publish(frame, status, True)
                else:
                    status = self.session.submit(frame, time_ms)
                    self._publish(frame, status)
                if self.session.state == "awaiting_cap":
                    if not live:
                        break
                    self.stage_changed.emit("top", status.cue)
                elif self.session.state != "recording":
                    break
        finally:
            source.close()
        if self.session is None or self.discard_requested.is_set():
            return
        if self.session.state == "awaiting_cap" and not live:
            self._cap_from_still()
        if self.discard_requested.is_set():
            return
        if self.session.state in {"recording", "awaiting_cap"}:
            self.session.stop()
        self.stage_changed.emit("analysis", "Camera closed. Reading the label and estimating visible contents.")
        self.result = self.session.result()

    def run(self):
        try:
            self._collect()
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
        finally:
            if self.session is not None and (self.discard_requested.is_set() or self.error):
                try:
                    self.session.cancel()
                except Exception as exc:
                    self.error += f" Could not discard the recording. {exc}"


class ExportJob(QThread):
    def __init__(self, result: Result, directory: Path):
        super().__init__()
        self.result = result
        self.directory = directory
        self.path: Path | None = None
        self.error = ""

    def run(self):
        try:
            save = self.result.accept if self.result.state == "complete" else self.result.export
            self.path = save(self.directory)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
