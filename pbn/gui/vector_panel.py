"""Vector stage controls: vectorize, then edit the shapes. Sizes are in mm."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFormLayout, QGridLayout,
                               QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget)

from ..core.model import hex_color
from .widgets import color_icon, hint, mm_spin, section


# Hand tools for the shapes: key, label.
TOOLS = [
    ("off", "Off (pan / select)"),
    ("fill", "Fill"),
    ("brush", "Brush"),
    ("fix", "Fix brush"),
    ("erase", "Eraser"),
]


def _row(*widgets) -> QWidget:
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    for w in widgets:
        if w is None:
            row.addStretch()
        else:
            row.addWidget(w)
    box = QWidget()
    box.setLayout(row)
    return box


class VectorPanel(QWidget):
    vectorizeRequested = Signal()
    # op, value (mm, mm² or px), palette index or None
    opRequested = Signal(str, float, object)
    toolChanged = Signal(str)               # one of TOOLS
    brushChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.mm_per_px: float | None = None
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.vectorize_btn = QPushButton("Vectorize")
        self.vectorize_btn.clicked.connect(self.vectorizeRequested)

        self.tools = QButtonGroup(self)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        for i, (key, label) in enumerate(TOOLS):
            b = QPushButton(label)
            b.setCheckable(True)
            self.tools.addButton(b, i)
            if i == 0:
                grid.addWidget(b, 0, 0, 1, 2)
            else:
                grid.addWidget(b, 1 + (i - 1) // 2, (i - 1) % 2)
        self.tools.button(0).setChecked(True)
        self.tools.idClicked.connect(lambda i: self.toolChanged.emit(TOOLS[i][0]))
        tools_w = QWidget()
        tools_w.setLayout(grid)
        self.fill_color = QComboBox()
        self.fill_color.currentIndexChanged.connect(lambda _: self.brushChanged.emit())
        self.brush = mm_spin(3.0, 0.1, 500, 0.5, 2)
        self.brush.valueChanged.connect(lambda _: self.brushChanged.emit())
        self.grow_figure = QCheckBox("Brush can grow the figure")
        form = QFormLayout()
        form.addRow("Color", self.fill_color)
        form.addRow("Brush radius", self.brush)
        form.addRow("", self.grow_figure)
        fill_w = QWidget()
        fill_w.setLayout(form)

        self.min_area = mm_spin(20, 0.1, 100000, 5, 1, " mm²")
        small_btn = QPushButton("Apply")
        small_btn.clicked.connect(lambda: self.opRequested.emit(
            "remove_small", self.min_area.value(), self.small_target.currentData()))
        unnum_btn = QPushButton("Remove patches too small for a number")
        unnum_btn.clicked.connect(lambda: self.opRequested.emit(
            "unnumbered", 0.0, self.small_target.currentData()))
        self.small_target = QComboBox()
        form = QFormLayout()
        form.addRow("Apply to", self.small_target)
        form.addRow("Smaller than", _row(self.min_area, None, small_btn))
        form.addRow("", unnum_btn)
        small_w = QWidget()
        small_w.setLayout(form)

        self.color = QComboBox()
        self.color_mm = mm_spin(1.0, 0.05, 100, 0.25, 2)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        for i, (key, label) in enumerate([("grow", "Grow"), ("shrink", "Shrink"),
                                          ("open", "Remove thin parts"),
                                          ("close", "Fill notches")]):
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, k=key: self.opRequested.emit(
                k, self.color_mm.value(), self.color.currentData()))
            grid.addWidget(b, i // 2, i % 2)
        btns = QWidget()
        btns.setLayout(grid)
        form = QFormLayout()
        form.addRow("Color", self.color)
        form.addRow("By", self.color_mm)
        color_w = QWidget()
        color_w.setLayout(form)

        self.outline_mm = mm_spin(1.0, 0.05, 100, 0.25, 2)
        grow_o = QPushButton("Grow")
        grow_o.clicked.connect(lambda: self.opRequested.emit(
            "outline", self.outline_mm.value(), None))
        shrink_o = QPushButton("Shrink")
        shrink_o.clicked.connect(lambda: self.opRequested.emit(
            "outline", -self.outline_mm.value(), None))
        outline_w = _row(self.outline_mm, None, grow_o, shrink_o)

        self.smooth_px = mm_spin(2.0, 0.25, 50, 0.25, 2, " px")
        self.smooth_target = QComboBox()
        smooth_btn = QPushButton("Apply")
        smooth_btn.clicked.connect(lambda: self.opRequested.emit(
            "smooth", self.smooth_px.value(), self.smooth_target.currentData()))
        form = QFormLayout()
        form.addRow("Borders of", self.smooth_target)
        form.addRow("Strength", _row(self.smooth_px, None, smooth_btn))
        smooth_w = QWidget()
        smooth_w.setLayout(form)

        lay = QVBoxLayout(self)
        lay.addWidget(section("Vectorize", _row(self.vectorize_btn, None), self.status,
                              hint("Turns the patches into shapes, smoothed with the Smoothing "
                                   "of the Paths section (Size & export). The shapes tile the "
                                   "figure exactly, so each border is one engraved line. After "
                                   "this the pixel tabs are locked: undo Vectorize to use them "
                                   "again. Right-click a patch to recolor, merge or remove it.")))
        self.edit_sections = [
            section("Paint patches", tools_w, fill_w,
                    hint("Fill: drag from a patch onto another to give it that color, or "
                         "click patches to fill them with the color above. Brush: paint the "
                         "color; it stays inside the figure unless Brush can grow the figure "
                         "is on. Fix brush: what you paint over goes to the patches around "
                         "it, so thin connections, specks and ragged edges disappear. "
                         "Eraser: cut away from the figure. Ctrl+click picks the color under "
                         "the mouse, and so does clicking a color in the Palette tab. [ and ] "
                         "change the brush size. Every stroke can be undone.")),
            section("Remove small patches", small_w,
                    hint("Merges each patch smaller than this, or too small for its number "
                         "at the smallest number height, into the neighbor it shares the "
                         "longest border with.")),
            section("Grow or shrink a color", color_w, btns,
                    hint("Grow takes the space from the neighbors; Shrink gives it to the "
                         "nearest neighbors. Remove thin parts drops the parts of the color "
                         "thinner than twice this; Fill notches fills its gaps narrower than "
                         "twice this. The outline stays where it is.")),
            section("Outline", outline_w,
                    hint("Grows or shrinks the whole figure, for instance to allow for the "
                         "width the laser burns away.")),
            section("Smooth borders", smooth_w,
                    hint("Smooths the borders again, all or those of one color; the points "
                         "where borders meet stay put.")),
        ]
        for w in self.edit_sections:
            lay.addWidget(w)
        lay.addStretch()
        self.set_stage(False, False)

    def set_stage(self, has_colors: bool, has_vector: bool, faces: int = 0) -> None:
        self.vectorize_btn.setEnabled(has_colors and not has_vector)
        if not has_vector and self.tool() != "off":
            self.set_tool("off", emit=True)
        for w in self.edit_sections:
            w.setEnabled(has_vector)
        if has_vector:
            self.status.setText(f"<b>Vectorized:</b> {faces} shapes.")
        elif has_colors:
            self.status.setText("Not vectorized yet: the colors are still pixels.")
        else:
            self.status.setText("Reduce the colors first (Colors tab).")

    def set_palette(self, palette) -> None:
        for combo, allow_all in ((self.color, False), (self.small_target, True),
                                 (self.smooth_target, True), (self.fill_color, False)):
            current = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            if allow_all:
                combo.addItem("All colors", None)
            for i, c in enumerate(palette):
                combo.addItem(color_icon(c), f"{i + 1}: {hex_color(c)}", i)
            idx = combo.findData(current)
            combo.setCurrentIndex(max(0, idx))
            combo.blockSignals(False)

    def tool(self) -> str:
        return TOOLS[self.tools.checkedId()][0]

    def set_tool(self, key: str, emit: bool = False) -> None:
        i = [k for k, _ in TOOLS].index(key)
        self.tools.button(i).setChecked(True)
        if emit:
            self.toolChanged.emit(key)

    def fill_index(self) -> int | None:
        return self.fill_color.currentData()

    def set_fill_index(self, index: int) -> None:
        i = self.fill_color.findData(index)
        if i >= 0:
            self.fill_color.setCurrentIndex(i)

    def select_color(self, index: int) -> None:
        i = self.color.findData(index)
        if i >= 0:
            self.color.setCurrentIndex(i)
