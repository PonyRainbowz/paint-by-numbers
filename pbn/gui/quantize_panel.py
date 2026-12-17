"""Color reduction controls."""
from __future__ import annotations

import json

from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QHBoxLayout, QListWidget,
                               QListWidgetItem, QPushButton, QSlider, QSpinBox, QVBoxLayout,
                               QWidget)

from ..core.model import RGB, hex_color
from .widgets import color_icon, hint, pick_color, section

METHODS = [
    ("K-means clustering", "kmeans"),
    ("Fixed palette (nearest color)", "fixed"),
    ("Median cut", "median_cut"),
    ("Octree", "octree"),
]
REPS = [("Mean (Lab)", "mean"), ("Median", "median"), ("Most common pixel", "medoid")]


class QuantizePanel(QWidget):
    applyRequested = Signal(dict)
    pickToggled = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.method = QComboBox()
        for label, key in METHODS:
            self.method.addItem(label, key)
        self.k = QSpinBox()
        self.k.setRange(2, 32)
        self.k.setValue(6)
        self.rep = QComboBox()
        for label, key in REPS:
            self.rep.addItem(label, key)
        self.prefilter = QSlider(Qt.Orientation.Horizontal)
        self.prefilter.setRange(0, 6)
        self.prefilter.setValue(1)

        form = QFormLayout()
        form.addRow("Method", self.method)
        form.addRow("Colors", self.k)
        form.addRow("Cluster color", self.rep)
        form.addRow("Denoise first", self.prefilter)
        top = QWidget()
        top.setLayout(form)

        # Fixed palette: the colors you own.
        self.colors = QListWidget()
        self.colors.setMaximumHeight(130)
        self.colors.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.colors.itemDoubleClicked.connect(self._edit_color)
        add = QPushButton("Add…")
        add.clicked.connect(self._add_color)
        self.pick = QPushButton("Pick from image (I)")
        self.pick.setCheckable(True)
        self.pick.toggled.connect(self.pickToggled)
        rem = QPushButton("Remove")
        rem.clicked.connect(self._remove_colors)
        row = QHBoxLayout()
        for b in (add, self.pick, rem):
            row.addWidget(b)
        btns = QWidget()
        btns.setLayout(row)
        row.setContentsMargins(0, 0, 0, 0)
        self.snap = QCheckBox("Snap clustered colors to this list")
        lib = section("Your colors", self.colors, btns, self.snap,
                      hint("The paints you own. Used by 'Fixed palette', and optionally to snap "
                           "the clustered colors to them. Double-click a color to edit it."))

        self.apply = QPushButton("Apply color reduction")
        self.apply.setDefault(True)
        self.apply.clicked.connect(self._emit)

        lay = QVBoxLayout(self)
        lay.addWidget(top)
        lay.addWidget(lib)
        lay.addWidget(self.apply)
        lay.addStretch()

        self.method.currentIndexChanged.connect(self._update_enabled)
        self._load_library()
        self._update_enabled()

    # ------------------------------------------------------------ library
    def library(self) -> list[RGB]:
        return [self.colors.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.colors.count())]

    def add_color(self, color: RGB) -> None:
        color = tuple(int(c) for c in color)
        if color in self.library():
            return
        item = QListWidgetItem(color_icon(color), hex_color(color))
        item.setData(Qt.ItemDataRole.UserRole, color)
        self.colors.addItem(item)
        self._save_library()
        self._update_enabled()

    def _add_color(self):
        c = pick_color(self, (255, 255, 255), "Add palette color")
        if c:
            self.add_color(c)

    def _edit_color(self, item: QListWidgetItem):
        c = pick_color(self, item.data(Qt.ItemDataRole.UserRole), "Edit palette color")
        if c:
            item.setData(Qt.ItemDataRole.UserRole, c)
            item.setIcon(color_icon(c))
            item.setText(hex_color(c))
            self._save_library()

    def _remove_colors(self):
        for item in self.colors.selectedItems():
            self.colors.takeItem(self.colors.row(item))
        self._save_library()
        self._update_enabled()

    def _save_library(self):
        QSettings().setValue("palette_library", json.dumps([list(c) for c in self.library()]))

    def _load_library(self):
        try:
            for c in json.loads(QSettings().value("palette_library", "[]")):
                self.add_color(tuple(c))
        except (ValueError, TypeError):
            pass

    # ------------------------------------------------------------ apply
    def _update_enabled(self):
        fixed = self.method.currentData() == "fixed"
        self.k.setEnabled(not fixed)
        self.rep.setEnabled(not fixed)
        self.snap.setEnabled(not fixed)
        self.apply.setEnabled(not fixed or self.colors.count() > 0)

    def _emit(self):
        self.applyRequested.emit({
            "method": self.method.currentData(),
            "k": self.k.value(),
            "mode": self.rep.currentData(),
            "prefilter_strength": self.prefilter.value(),
            "fixed_palette": self.library(),
            "snap_library": self.library() if self.snap.isChecked() else None,
        })
