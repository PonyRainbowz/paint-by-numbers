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
        # Zooming keeps the point under the mouse in place (see wheelEvent), done by hand:
        # Qt's AnchorUnderMouse relies on its own mouse handling, which panning bypasses.
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        self.setMouseTracking(True)
        self._shape: tuple[int, int] | None = None
        self._press: QPoint | None = None
        self._stroke: list[tuple[float, float]] | None = None
        self._pan_last: QPoint | None = None   # last mouse position while panning
        self._panned = False                   # the current press moved the view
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
        # Room around the image, so it can be panned anywhere, even when zoomed out.
        h, w = new_shape
        self.scene().setSceneRect(-w, -h, 3 * w, 3 * h)
        self._shape = new_shape
        if refit:
            self.fit()

    def fit(self) -> None:
        if self._shape:
            h, w = self._shape
            self.fitInView(0, 0, w, h, Qt.AspectRatioMode.KeepAspectRatio)

    def _tool_cursor(self):
        return {PAN: Qt.CursorShape.OpenHandCursor, CLICK: Qt.CursorShape.CrossCursor,
                BRUSH: Qt.CursorShape.BlankCursor}[self.tool]

    def set_tool(self, tool: str) -> None:
        self.tool = tool
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.viewport().setCursor(self._tool_cursor())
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
        pos = e.position()
        anchor = self.mapToScene(pos.toPoint())
        self.scale(factor, factor)
        # Scroll so the scene point that was under the mouse is under it again.
        moved = self.mapFromScene(anchor) - pos.toPoint()
        self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() + moved.x())
        self.verticalScrollBar().setValue(self.verticalScrollBar().value() + moved.y())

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

    def _pans(self, button) -> bool:
        """Dragging with this button pans: middle and right always, left with the pan tool."""
        return (button in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton)
                or (button == Qt.MouseButton.LeftButton and self.tool == PAN))

    def mousePressEvent(self, e):
        self._press = e.position().toPoint()
        self._panned = False
        held = e.modifiers() & (Qt.KeyboardModifier.ControlModifier
                                | Qt.KeyboardModifier.ShiftModifier)
        if (self.tool == BRUSH and e.button() == Qt.MouseButton.LeftButton and self._shape
                and not held):  # Ctrl/Shift+click with a brush is a click, not a stroke
            p = self.mapToScene(self._press)
            self._stroke = [(p.y(), p.x())]
            self._draw_stroke()
            return
        if self._pans(e.button()):
            self._pan_last = self._press
        e.accept()

    def mouseReleaseEvent(self, e):
        if self._stroke is not None:
            pts = [(int(round(y)), int(round(x))) for y, x in self._stroke]
            self._stroke = None
            self._draw_stroke()
            self.stroked.emit(pts)
            return
        if self._pan_last is not None and not e.buttons() & (
                Qt.MouseButton.LeftButton | Qt.MouseButton.MiddleButton
                | Qt.MouseButton.RightButton):
            self._pan_last = None
            self.viewport().setCursor(self._tool_cursor())
        pos = e.position().toPoint()
        if self._panned or self._press is None or (pos - self._press).manhattanLength() > 4:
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
        elif self._pan_last is not None:
            if not self._panned and (pos - self._press).manhattanLength() > 4:
                self._panned = True
                self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
                self._cursor_item.setVisible(False)
            if self._panned:
                d = pos - self._pan_last
                self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - d.x())
                self.verticalScrollBar().setValue(self.verticalScrollBar().value() - d.y())
            self._pan_last = pos
        px = self._pixel(pos)
        self.hovered.emit(*(px if px else (-1, -1)))

    def leaveEvent(self, e):
        self._cursor_item.setVisible(False)
        super().leaveEvent(e)

    def contextMenuEvent(self, e):
        e.accept()  # handled on release
