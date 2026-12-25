"""Preview and evidence widgets. All coordinates are in the original image space."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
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
    """Edit the tube region in image space, independently of the widget's letterboxing."""

    guide_changed = Signal(object)
    _cursors = {
        "nw": Qt.CursorShape.SizeFDiagCursor, "se": Qt.CursorShape.SizeFDiagCursor,
        "ne": Qt.CursorShape.SizeBDiagCursor, "sw": Qt.CursorShape.SizeBDiagCursor,
        "n": Qt.CursorShape.SizeVerCursor, "s": Qt.CursorShape.SizeVerCursor,
        "e": Qt.CursorShape.SizeHorCursor, "w": Qt.CursorShape.SizeHorCursor,
        "move": Qt.CursorShape.OpenHandCursor,
    }

    def __init__(self):
        super().__init__()
        self.setMinimumSize(330, 245)
        self.setMouseTracking(True)
        self._editable = False
        self._guide_visible = True
        self._mirrored = False
        # Coordinates are fractions of the source, never the surrounding widget.
        self._selection: QRectF | None = None
        self._drag: tuple[str, QPointF, QRectF] | None = None
        self._draft: QRectF | None = None
        self.reset()

    def reset(self):
        self._end_drag()
        self.image = QImage()
        self.box = None
        self.top = False
        self.update()

    def _end_drag(self):
        self._drag = None
        self._draft = None
        self.unsetCursor()

    def set_editable(self, editable: bool):
        self._editable = editable
        if not editable:
            self._end_drag()
        self.update()

    def set_mirrored(self, enabled: bool):
        """Reflect the display and pointer together, keeping source pixels untouched."""
        self._end_drag()
        self._mirrored = enabled
        self.update()

    def _pointer(self, event) -> QPointF:
        pos = event.position()
        # The fitted image is centered in the widget, including any letterboxing.
        return QPointF(self.width() - pos.x(), pos.y()) if self._mirrored else pos

    def _cursor(self, handle: str | None):
        if self._mirrored and handle in {"nw", "ne", "sw", "se"}:
            handle = handle[0] + ("e" if handle[1] == "w" else "w")
        return self._cursors.get(handle, Qt.CursorShape.ArrowCursor)

    def set_guide_visible(self, visible: bool):
        self._guide_visible = visible
        if not visible:
            self._end_drag()
        self.update()

    def reset_guide(self):
        self._end_drag()
        self._selection = None
        self.update()
        box = self.guide_box()
        if box is not None:
            self.guide_changed.emit(box)

    def _region(self) -> QRectF:
        region = self._selection
        if region is None:
            width = min(0.92, 0.5 * self.image.height() / self.image.width())
            region = QRectF((1 - width) / 2, 0.075, width, 0.85)
        # A previously chosen region may be too small on a lower-resolution source.
        w = min(1., max(region.width(), 48 / self.image.width()))
        h = min(1., max(region.height(), 64 / self.image.height()))
        left = max(0., min(region.center().x() - w / 2, 1. - w))
        top = max(0., min(region.center().y() - h / 2, 1. - h))
        return QRectF(left, top, w, h)

    def guide_box(self) -> Box | None:
        """Return the committed region as an (x, y, width, height) source-pixel box."""
        if self.image.isNull():
            return None
        region = self._region()
        w, h = self.image.width(), self.image.height()
        left = max(0, min(w - 1, round(region.left() * w)))
        top = max(0, min(h - 1, round(region.top() * h)))
        right = min(w, max(left + 48, round(region.right() * w)))
        bottom = min(h, max(top + 64, round(region.bottom() * h)))
        return left, top, right - left, bottom - top

    def _guide(self, rect: QRectF) -> QRectF:
        region = self._draft if self._draft is not None else self._region()
        return QRectF(rect.left() + region.left() * rect.width(),
                      rect.top() + region.top() * rect.height(),
                      region.width() * rect.width(), region.height() * rect.height())

    @staticmethod
    def _relative(pos: QPointF, rect: QRectF) -> QPointF:
        return QPointF((pos.x() - rect.x()) / rect.width(), (pos.y() - rect.y()) / rect.height())

    @staticmethod
    def _handles(guide: QRectF) -> dict[str, QPointF]:
        x, y = guide.center().x(), guide.center().y()
        return {
            "nw": guide.topLeft(), "ne": guide.topRight(),
            "sw": guide.bottomLeft(), "se": guide.bottomRight(),
            "n": QPointF(x, guide.top()), "s": QPointF(x, guide.bottom()),
            "w": QPointF(guide.left(), y), "e": QPointF(guide.right(), y),
        }

    def _hit(self, pos: QPointF) -> str | None:
        if self.image.isNull() or not self._editable or not self._guide_visible or self.top:
            return None
        rect = _fitted(self.image, QRectF(self.rect()))
        guide = self._guide(rect)
        margin = min(10., guide.width() / 3, guide.height() / 3)
        if not guide.adjusted(-margin, -margin, margin, margin).contains(pos):
            return None
        vertical = ("n" if abs(pos.y() - guide.top()) <= margin else
                    "s" if abs(pos.y() - guide.bottom()) <= margin else "")
        horizontal = ("w" if abs(pos.x() - guide.left()) <= margin else
                      "e" if abs(pos.x() - guide.right()) <= margin else "")
        if vertical or horizontal:
            return vertical + horizontal
        return "move" if guide.contains(pos) else None

    def mousePressEvent(self, event):
        pos = self._pointer(event)
        handle = self._hit(pos)
        if handle is None or event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        rect = _fitted(self.image, QRectF(self.rect()))
        self._drag = handle, self._relative(pos, rect), self._region()
        self.setCursor(Qt.CursorShape.ClosedHandCursor if handle == "move" else self._cursor(handle))
        event.accept()

    def _drag_to(self, pos: QPointF):
        handle, anchor, start = self._drag
        rect = _fitted(self.image, QRectF(self.rect()))
        delta = self._relative(pos, rect) - anchor
        box = QRectF(start)
        if handle == "move":
            box.moveLeft(max(0., min(start.left() + delta.x(), 1. - start.width())))
            box.moveTop(max(0., min(start.top() + delta.y(), 1. - start.height())))
        else:
            # Keep the opposing edge fixed and leave room to grab the handles.
            min_w = min(start.width(), max(48 / self.image.width(), 30 / rect.width()))
            min_h = min(start.height(), max(64 / self.image.height(), 30 / rect.height()))
            if "w" in handle:
                box.setLeft(max(0., min(start.left() + delta.x(), start.right() - min_w)))
            if "e" in handle:
                box.setRight(min(1., max(start.right() + delta.x(), start.left() + min_w)))
            if "n" in handle:
                box.setTop(max(0., min(start.top() + delta.y(), start.bottom() - min_h)))
            if "s" in handle:
                box.setBottom(min(1., max(start.bottom() + delta.y(), start.top() + min_h)))
        self._draft = box
        self.update()

    def mouseMoveEvent(self, event):
        pos = self._pointer(event)
        if self._drag is not None:
            self._drag_to(pos)
        else:
            self.setCursor(self._cursor(self._hit(pos)))

    def mouseReleaseEvent(self, event):
        if self._drag is None or event.button() != Qt.MouseButton.LeftButton:
            super().mouseReleaseEvent(event)
            return
        pos = self._pointer(event)
        self._drag_to(pos)
        changed = self._draft != self._region()
        if changed:
            self._selection = self._draft
        self._end_drag()
        self.setCursor(self._cursor(self._hit(pos)))
        if changed:
            self.guide_changed.emit(self.guide_box())
        event.accept()

    def show_frame(self, image: Image, box: Box | None, top: bool):
        if top != self.top:
            self._end_drag()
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
            if self._mirrored:
                p.translate(area.width(), 0.0)
                p.scale(-1.0, 1.0)
            p.drawImage(rect, self.image)
            if self.top:
                radius = min(rect.width(), rect.height()) * 0.23
                p.setPen(QPen(QColor("#f1f8ff"), 2, Qt.PenStyle.DashLine))
                p.drawEllipse(rect.center(), radius, radius)
            else:
                if self.box is not None:
                    x, y, w, h = self.box
                    scale = rect.width() / self.image.width()
                    p.setPen(QPen(QColor("#5affcc"), 2))
                    p.drawRect(QRectF(rect.x() + x * scale, rect.y() + y * scale, w * scale, h * scale))
                if not self._guide_visible:
                    return
                guide = self._guide(rect)
                shade = QPainterPath()
                shade.setFillRule(Qt.FillRule.OddEvenFill)
                shade.addRect(rect)
                shade.addRect(guide)
                p.fillPath(shade, QColor(10, 25, 42, 110))
                for color, stroke in (("#142433", 4), ("#ffdc77", 2)):
                    p.setPen(QPen(QColor(color), stroke))
                    p.drawRect(guide)
                if self._editable:
                    p.setPen(QPen(QColor("#142433"), 2))
                    p.setBrush(QColor("#ffdc77"))
                    for handle in self._handles(guide).values():
                        p.drawRoundedRect(QRectF(handle.x() - 5, handle.y() - 5, 10, 10), 2, 2)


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
