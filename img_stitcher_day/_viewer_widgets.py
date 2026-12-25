"""Preview and evidence widgets. All coordinates are in the original image space."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QGraphicsScene, QGraphicsView, QWidget

from .models import Box, Image, Progress


def _pixels(bgr: Image) -> QImage:
    pixels = np.ascontiguousarray(bgr)
    height, width = pixels.shape[:2]
    # Qt may retain this image beyond the lifetime of a decoder buffer.
    return QImage(pixels.data, width, height, pixels.strides[0], QImage.Format.Format_BGR888).copy()


def _fitted(image: QImage, area: QRectF) -> QRectF:
    scale = min(area.width() / image.width(), area.height() / image.height())
    rect = QRectF(0, 0, image.width() * scale, image.height() * scale)
    rect.moveCenter(area.center())
    return rect


class Preview(QWidget):
    """Camera framing guide in the same unmirrored orientation as the recorded image."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(330, 245)
        self.reset()

    def reset(self):
        self.image = QImage()
        self.box = None
        self.top = False
        self.update()

    def show_frame(self, image: Image, box: Box | None, top: bool):
        self.image = _pixels(image)
        self.box, self.top = box, top
        self.update()

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            area = QRectF(self.rect())
            p.fillRect(area, QColor("#122535"))
            if self.image.isNull():
                p.setPen(QColor("#bed3e4"))
                p.drawText(area, Qt.AlignmentFlag.AlignCenter, "Open a camera or select a video")
                return
            rect = _fitted(self.image, area)
            p.drawImage(rect, self.image)
            h = rect.height() * 0.83
            guide = QRectF(0, 0, h * 0.23, h)
            guide.moveCenter(rect.center())
            p.setPen(QPen(QColor("#f1f8ff"), 2, Qt.PenStyle.DashLine))
            if self.top:
                radius = min(rect.width(), rect.height()) * 0.23
                p.drawEllipse(rect.center(), radius, radius)
            else:
                p.drawRoundedRect(guide, 12, 12)
                if self.box is not None:
                    x, y, w, h = self.box
                    scale = rect.width() / self.image.width()
                    p.setPen(QPen(QColor("#5affcc"), 2))
                    p.drawRect(QRectF(rect.x() + x * scale, rect.y() + y * scale, w * scale, h * scale))


class WrapPreview(QWidget):
    """Display both the visual strip and coverage at actual angular locations."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(90)
        self.clear()

    def clear(self):
        self.strip = QImage()
        self.gaps = [(0, 360)]
        self.update()

    def set_progress(self, status: Progress):
        if status.preview is not None and status.preview.size:
            self.strip = _pixels(status.preview)
        self.gaps = status.gaps if status.coverage else [(0, 360)]
        self.update()

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            area = QRectF(self.rect())
            p.fillRect(area, QColor("#e4ecf1"))
            if not self.strip.isNull():
                p.drawImage(area.adjusted(0, 0, 0, -10), self.strip)
            else:
                p.setPen(QColor("#4b6577"))
                p.drawText(area, Qt.AlignmentFlag.AlignCenter, "No label strips captured")
            bar = QRectF(0, area.bottom() - 8, area.width(), 8)
            p.fillRect(bar, QColor("#09836d"))
            for start, end in self.gaps:
                for a, b in ([(start, end)] if end >= start else [(start, 360), (0, end)]):
                    p.fillRect(QRectF(a * bar.width() / 360, bar.y(),
                                      (b - a) * bar.width() / 360, bar.height()),
                               QColor("#d19b45"))


class Evidence(QGraphicsView):
    """Pan and magnify an original view. Highlight source pixels without altering them."""

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QColor("#122535"))
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setMinimumSize(290, 200)
        self.fitting = True

    def show_image(self, image: Image, box: Box | None):
        scene = self.scene()
        scene.clear()
        picture = scene.addPixmap(QPixmap.fromImage(_pixels(image)))
        scene.setSceneRect(picture.boundingRect())
        self.region = QRectF(*box) if box else None
        if self.region is not None:
            for color, width in (("#122535", 4), ("#57ffda", 2)):
                pen = QPen(QColor(color), width)
                pen.setCosmetic(True)
                scene.addRect(self.region, pen)
        self.fit()

    def fit(self):
        self.fitting = True
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def focus_region(self):
        if self.region is not None:
            self.fitting = False
            self.fitInView(self.region.adjusted(-12, -12, 12, 12), Qt.AspectRatioMode.KeepAspectRatio)

    def zoom(self, ratio: float):
        if 0.01 < self.transform().m11() * ratio < 100:
            self.fitting = False
            self.scale(ratio, ratio)

    def wheelEvent(self, event):
        if event.angleDelta().y():
            self.zoom(1.2 if event.angleDelta().y() > 0 else 1 / 1.2)
            event.accept()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if getattr(self, "fitting", False):
            self.fit()
