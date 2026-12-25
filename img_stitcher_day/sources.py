"""Explicit camera selection and local clip decoding. Never open a source at import."""
from __future__ import annotations

import math
import sys
import time
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from .models import Frame, Image


def load_photo(path: Path) -> Image:
    """Decode local bytes without interpreting an image path as a network URL."""
    data = np.frombuffer(Path(path).read_bytes(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError("Cannot decode this photograph.")
    return image


class Source:
    """Context-managed source. Camera loss is an error, clip exhaustion returns None."""

    def __init__(self, *, camera: int | None = None, video: Path | None = None):
        if (camera is None) == (video is None):
            raise ValueError("Select exactly one local camera index or video file.")
        self._device = self._container = self._frames = None
        self._origin = None
        self.fps: float | None = None
        if camera is not None:
            if type(camera) is not int or camera < 0:
                raise ValueError("Camera index must be a non-negative integer.")
            if sys.platform == "darwin":
                # Use the macOS camera backend and its native privacy prompt.
                device = cv2.VideoCapture(camera, cv2.CAP_AVFOUNDATION)
            else:
                device = cv2.VideoCapture(camera)
            if not device.isOpened():
                device.release()
                if sys.platform == "darwin":
                    raise OSError(
                        f"Camera {camera} could not open. Check the index and allow the "
                        "launching app to use the camera in System Settings → Privacy & "
                        "Security → Camera. Reopen the app after granting access."
                    )
                raise OSError(f"Camera {camera} could not open. Check the index and camera permission.")
            self._device = device
            rate = device.get(cv2.CAP_PROP_FPS)
            if math.isfinite(rate) and rate > 0:
                self.fps = rate
        else:
            path = Path(video).expanduser()
            if not path.is_file():
                raise FileNotFoundError("Choose a regular local video file.")
            self._container = av.open(str(path.resolve()), options={"protocol_whitelist": "file"})
            try:
                if len(self._container.streams.video) != 1:
                    raise ValueError("Select a file with exactly one video track.")
                stream = self._container.streams.video[0]
                if stream.average_rate:
                    self.fps = float(stream.average_rate)
                self._frames = iter(self._container.decode(stream))
            except Exception:
                self.close()
                raise

    def read(self) -> tuple[Image, int] | None:
        if self._device is not None:
            ok, image = self._device.read()
            if not ok:
                raise OSError("Selected camera stopped delivering frames.")
            now = time.monotonic_ns()
            if self._origin is None:
                self._origin = now
            return image, (now - self._origin) // 1_000_000
        if self._frames is None:
            raise RuntimeError("Source is closed.")
        frame = next(self._frames, None)
        if frame is None:
            return None
        if frame.time is None:
            raise ValueError("Video frame has no presentation timestamp.")
        if self._origin is None:
            self._origin = frame.time
        if frame.rotation % 90:
            raise ValueError("Video rotation must be a multiple of 90 degrees.")
        image = frame.to_ndarray(format="bgr24")
        if frame.rotation:
            image = np.ascontiguousarray(np.rot90(image, frame.rotation // 90))
        return image, round((frame.time - self._origin) * 1000)

    def close(self) -> None:
        if self._device is not None:
            self._device.release()
            self._device = None
        if self._container is not None:
            self._container.close()
            self._container = self._frames = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class Recorder:
    """Write a silent, timestamped recording of submitted frames, not the desktop."""

    def __init__(self, path: Path, first: Frame, fps: float | None):
        self.file = av.open(str(path), "w", format="mp4")
        self.shape = first.image.shape
        self.start_ms = first.time_ms
        try:
            rate = Fraction(str(fps)).limit_denominator(1001) if fps else None
            self.stream = self.file.add_stream(
                "libx264", rate=rate, options={"preset": "veryfast", "crf": "16"}
            )
            h, w = self.shape[:2]
            self.stream.width, self.stream.height = w + w % 2, h + h % 2
            self.stream.pix_fmt = "yuv420p"
            self.stream.codec_context.time_base = Fraction(1, 1000)
        except Exception:
            self.file.close()
            raise

    def write(self, frame: Frame):
        if frame.image.shape != self.shape:
            raise ValueError("Frame dimensions changed. Start a new attempt.")
        image = frame.image
        h, w = image.shape[:2]
        if h % 2 or w % 2:
            image = cv2.copyMakeBorder(image, 0, h % 2, 0, w % 2, cv2.BORDER_CONSTANT)
        encoded = av.VideoFrame.from_ndarray(image, format="bgr24")
        encoded.pts = frame.time_ms - self.start_ms
        encoded.time_base = Fraction(1, 1000)
        for packet in self.stream.encode(encoded):
            self.file.mux(packet)

    def close(self):
        try:
            for packet in self.stream.encode():
                self.file.mux(packet)
        finally:
            self.file.close()

