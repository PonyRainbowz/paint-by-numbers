"""Small shared UI helpers."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QEvent, QObject
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (QAbstractScrollArea, QAbstractSlider, QAbstractSpinBox,
                               QApplication, QColorDialog, QComboBox, QDoubleSpinBox, QFrame,
                               QLabel, QScrollBar, QVBoxLayout, QWidget)

from ..core.model import RGB


def to_qimage(rgb: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def color_icon(color: RGB, size: int = 20, warn: bool = False) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(QColor(0, 0, 0, 0))
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QColor(90, 90, 90))
    p.setBrush(QColor(*color))
    p.drawRoundedRect(1, 1, size - 2, size - 2, 4, 4)
    if warn:
        p.setPen(QColor(0, 0, 0, 0))
        p.setBrush(QColor(255, 0, 64))
        p.drawEllipse(size // 2, size // 2, size // 2 - 1, size // 2 - 1)
    p.end()
    return QIcon(pm)


def pick_color(parent, current: RGB, title: str = "Choose color") -> RGB | None:
    c = QColorDialog.getColor(QColor(*current), parent, title)
    if not c.isValid():
        return None
    return (c.red(), c.green(), c.blue())


def mm_spin(value: float, lo: float = 0.0, hi: float = 1000.0, step: float = 0.5,
            decimals: int = 2, suffix: str = " mm") -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    s.setSuffix(suffix)
    return s


def section(title: str, *widgets: QWidget) -> QFrame:
    box = QFrame()
    box.setFrameShape(QFrame.Shape.StyledPanel)
    lay = QVBoxLayout(box)
    lay.setContentsMargins(8, 6, 8, 8)
    head = QLabel(f"<b>{title}</b>")
    lay.addWidget(head)
    for w in widgets:
        lay.addWidget(w)
    return box


def hint(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet("color: palette(placeholder-text); font-size: 11px;")
    return lab


class NoWheelOnInputs(QObject):
    """App-wide event filter: the mouse wheel never changes spin boxes, dropdowns or sliders.

    The wheel scrolls the panel they are in instead, so scrolling through the
    settings can't change them by accident.
    """

    def eventFilter(self, obj, event):
        if event.type() != QEvent.Type.Wheel or not isinstance(obj, QWidget):
            return False
        if isinstance(obj, QScrollBar):
            return False
        w = obj
        while w is not None and not isinstance(w, (QAbstractSpinBox, QComboBox, QAbstractSlider)):
            w = w.parentWidget()
        if w is None:
            return False
        area = w.parentWidget()
        while area is not None and not isinstance(area, QAbstractScrollArea):
            area = area.parentWidget()
        if area is not None:
            QApplication.sendEvent(area.verticalScrollBar(), event)
        return True
