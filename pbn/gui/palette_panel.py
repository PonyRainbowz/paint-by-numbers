"""Colors of the reduced image: recolor and merge."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout, QWidget

from ..core.model import EXCLUDED, hex_color
from .widgets import color_icon, hint, pick_color


class PalettePanel(QWidget):
    recolorRequested = Signal(int, tuple)
    mergeRequested = Signal(int, list)
    selected = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.palette: tuple = ()
        self.list = QListWidget()
        self.list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.list.itemDoubleClicked.connect(lambda it: self.recolor(self.list.row(it)))
        self.list.currentRowChanged.connect(lambda r: r >= 0 and self.selected.emit(r))
        recolor = QPushButton("Recolor…")
        recolor.clicked.connect(lambda: self.list.currentRow() >= 0 and self.recolor(self.list.currentRow()))
        merge = QPushButton("Merge selected")
        merge.clicked.connect(self._merge)
        row = QHBoxLayout()
        row.addWidget(recolor)
        row.addWidget(merge)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.list)
        lay.addLayout(row)
        lay.addWidget(hint("The number of a color is its position in this list. Select a color to highlight it. "
                           "Recoloring changes the color everywhere. Merging joins colors into "
                           "the first selected one."))

    def set_state(self, labels, palette) -> None:
        self.palette = palette
        self.list.blockSignals(True)
        row = self.list.currentRow()
        self.list.clear()
        if labels is not None:
            lab = np.asarray(labels)
            counts = np.bincount(lab[lab != EXCLUDED].ravel(), minlength=len(palette))
        else:
            counts = []
        total = max(1, int(np.sum(counts)))
        for i, c in enumerate(palette):
            pct = 100 * counts[i] / total if len(counts) else 0
            item = QListWidgetItem(color_icon(c), f"{i + 1}:  {hex_color(c)}   {pct:.1f}%")
            item.setData(Qt.ItemDataRole.UserRole, i)
            self.list.addItem(item)
        if 0 <= row < self.list.count():
            self.list.setCurrentRow(row)
        self.list.blockSignals(False)

    def recolor(self, index: int) -> None:
        c = pick_color(self, self.palette[index], f"Recolor color {index + 1}")
        if c:
            self.recolorRequested.emit(index, c)

    def _merge(self):
        rows = sorted(self.list.row(i) for i in self.list.selectedItems())
        cur = self.list.currentRow()
        if len(rows) < 2:
            return
        keep = cur if cur in rows else rows[0]
        self.mergeRequested.emit(keep, [r for r in rows if r != keep])
