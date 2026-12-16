"""Zoomable, pannable image view that reports clicked pixels and brush strokes."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QGraphicsEllipseItem, QGraphicsPathItem, QGraphicsPixmapItem,
                               QGraphicsScene, QGraphicsView)

from .widgets import to_qimage

PAN, CLICK, BRUSH = "pan", "click", "brush"


class ImageCanvas(QGraphicsView):
    clicked = Signal(int, int, bool)            # y, x, modifier held (Ctrl/Shift)
    contextRequested = Signal(int, int, QPoint)  # y, x, global position
    hovered = Signal(int, int)                  # y, x (-1 when outside)
    stroked = Signal(list)                      # brush stroke: [(y, x), ...] in image pixels

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self._item = QGraphicsPixmapItem()
        self._item.setTransformationMode(Qt.TransformationMode.FastTransformation)
        self.scene().addItem(self._item)
        self._stroke_item = QGraphicsPathItem()
        self._stroke_item.setZValue(2)
        self.scene().addItem(self._stroke_item)
        self._cursor_item = QGraphicsEllipseItem()
        self._cursor_item.setZValue(3)
        self._cursor_item.setPen(QPen(QColor(255, 255, 255), 0))
        self._cursor_item.setVisible(False)
        self.scene().addItem(self._cursor_item)
        self.setBackgroundBrush(QColor(38, 38, 42))
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        self.setMouseTracking(True)
        self._shape: tuple[int, int] | None = None
        self._press: QPoint | None = None
        self._stroke: list[tuple[float, float]] | None = None
        self.tool = PAN
        self.brush_radius = 10
        self.brush_color = QColor(255, 80, 80, 140)
        self.set_tool(PAN)

    # ------------------------------------------------------------ image
    def set_image(self, rgb: np.ndarray | None, scale: float = 1.0) -> None:
        """Show `rgb`; `scale` is image pixels per working pixel (for hi-res previews)."""
        if rgb is None:
            self._item.setPixmap(QPixmap())
            self._shape = None
            return
        new_shape = (int(round(rgb.shape[0] / scale)), int(round(rgb.shape[1] / scale)))
        refit = new_shape != self._shape
        self._item.setPixmap(QPixmap.fromImage(to_qimage(rgb)))
        self._item.setScale(1.0 / scale)
        self._item.setTransformationMode(Qt.TransformationMode.SmoothTransformation if scale > 1
                                         else Qt.TransformationMode.FastTransformation)
        self.scene().setSceneRect(0, 0, new_shape[1], new_shape[0])
        self._shape = new_shape
        if refit:
            self.fit()

    def fit(self) -> None:
        if self._shape:
            self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def set_tool(self, tool: str) -> None:
        self.tool = tool
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag if tool == PAN
                         else QGraphicsView.DragMode.NoDrag)
        cursor = {PAN: Qt.CursorShape.OpenHandCursor, CLICK: Qt.CursorShape.CrossCursor,
                  BRUSH: Qt.CursorShape.BlankCursor}[tool]
        self.viewport().setCursor(cursor)
        self._cursor_item.setVisible(False)

    # ------------------------------------------------------------ events
    def _pixel(self, pos) -> tuple[int, int] | None:
        if self._shape is None:
            return None
        p = self.mapToScene(pos)
        y, x = int(np.floor(p.y())), int(np.floor(p.x()))
        if 0 <= y < self._shape[0] and 0 <= x < self._shape[1]:
            return y, x
        return None

    def wheelEvent(self, e):
        # One mouse-wheel notch (120) zooms ~10%; touchpads zoom smoothly.
        dy = e.angleDelta().y()
        if dy == 0:
            return
        factor = 2 ** (dy / 840)
        current = self.transform().m11()
        if not (0.02 < current * factor < 64):
            return
        self.scale(factor, factor)

    def _draw_stroke(self):
        path = QPainterPath()
        if self._stroke:
            path.moveTo(QPointF(self._stroke[0][1], self._stroke[0][0]))
            for y, x in self._stroke[1:]:
                path.lineTo(QPointF(x, y))
            if len(self._stroke) == 1:
                path.lineTo(QPointF(self._stroke[0][1] + 0.01, self._stroke[0][0]))
        pen = QPen(self.brush_color, 2 * self.brush_radius, Qt.PenStyle.SolidLine,
                   Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        self._stroke_item.setPen(pen)
        self._stroke_item.setPath(path)

    def _move_cursor(self, pos):
        p = self.mapToScene(pos)
        r = self.brush_radius
        self._cursor_item.setRect(p.x() - r, p.y() - r, 2 * r, 2 * r)
        self._cursor_item.setVisible(self.tool == BRUSH)

    def mousePressEvent(self, e):
        self._press = e.position().toPoint()
        if self.tool == BRUSH and e.button() == Qt.MouseButton.LeftButton and self._shape:
            p = self.mapToScene(self._press)
            self._stroke = [(p.y(), p.x())]
            self._draw_stroke()
            return
        if self.tool != PAN and e.button() == Qt.MouseButton.MiddleButton:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        if self._stroke is not None:
            pts = [(int(round(y)), int(round(x))) for y, x in self._stroke]
            self._stroke = None
            self._draw_stroke()
            self.stroked.emit(pts)
            return
        super().mouseReleaseEvent(e)
        if self.tool != PAN:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.viewport().setCursor(Qt.CursorShape.CrossCursor if self.tool == CLICK
                                      else Qt.CursorShape.BlankCursor)
        pos = e.position().toPoint()
        if self._press is None or (pos - self._press).manhattanLength() > 4:
            return
        px = self._pixel(pos)
        if px is None:
            return
        if e.button() == Qt.MouseButton.LeftButton:
            mod = bool(e.modifiers() & (Qt.KeyboardModifier.ControlModifier
                                        | Qt.KeyboardModifier.ShiftModifier))
            self.clicked.emit(px[0], px[1], mod)
        elif e.button() == Qt.MouseButton.RightButton:
            self.contextRequested.emit(px[0], px[1], e.globalPosition().toPoint())

    def mouseMoveEvent(self, e):
        pos = e.position().toPoint()
        if self.tool == BRUSH:
            self._move_cursor(pos)
        if self._stroke is not None:
            p = self.mapToScene(pos)
            self._stroke.append((p.y(), p.x()))
            self._draw_stroke()
        else:
            super().mouseMoveEvent(e)
        px = self._pixel(pos)
        self.hovered.emit(*(px if px else (-1, -1)))

    def leaveEvent(self, e):
        self._cursor_item.setVisible(False)
        super().leaveEvent(e)

    def contextMenuEvent(self, e):
        e.accept()  # handled on release
