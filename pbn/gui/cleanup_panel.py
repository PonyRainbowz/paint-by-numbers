"""Clean up the reduced colors: painting by hand, and automatic operations on the patches.

The hand tools are the tool bar's actions; the main window puts their buttons in
`tool_box`. Sizes are in mm (areas in mm²).
"""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGridLayout, QHBoxLayout,
                               QLabel, QPushButton, QVBoxLayout, QWidget)

from ..core.model import hex_color
from .widgets import LengthSpin, color_icon, hint, section

# What each hand tool does, shown under the tool buttons for the chosen tool.
TOOL_HELP = {
    "pan": "Choose a tool to paint by hand. Every stroke can be undone.",
    "fill": "Click a patch to give it the color below, or drag from a patch onto another to "
            "give it the first one's color. Ctrl+click picks the color under the mouse.",
    "brush": "Drag to paint the color below. With Brush can grow the piece, painting past the "
             "edge adds to the piece, for instance to fill a notch in the outline. Ctrl+click "
             "picks the color under the mouse.",
    "fix": "Drag over a hole, speck or ragged edge: what you paint over takes the colors "
           "around it, so it disappears into its surroundings.",
    "erase": "Drag to cut away from the piece, for instance a protrusion in the outline.",
}

# key, title, what it does, default (mm or mm²; None: no size), area
OPS = [
    ("remove_small", "Remove small patches",
     "Patches with a smaller area are filled with the colors around them.", 20.0, True),
    ("unnumbered", "Remove patches too small for their number",
     "Patches where the number doesn't fit at the smallest number height (Export step) are "
     "filled with the colors around them.", None, False),
    ("thin", "Remove thin parts",
     "Lines, spurs and narrow bridges thinner than this are given to the colors around them.",
     2.0, False),
    ("gaps", "Fill narrow gaps",
     "Cracks and notches narrower than this are filled in each patch. Separate patches stay "
     "separate.", 2.0, False),
    ("smooth", "Smooth edges",
     "Every pixel takes the most common color within this width, which evens out ragged "
     "edges.", 2.0, False),
]


class CleanupPanel(QWidget):
    # op, size in px (px² for areas), size in mm (mm²), target palette index or None
    opRequested = Signal(str, int, float, object)
    paintBrushChanged = Signal()
    paintColorChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._palette: tuple = ()

        # Painting by hand.
        self.tool_box = QWidget()  # the main window adds the tool buttons
        QHBoxLayout(self.tool_box).setContentsMargins(0, 0, 0, 0)
        self.paint_color = QComboBox()
        self.paint_color.currentIndexChanged.connect(lambda _: self.paintColorChanged.emit())
        self.paint_brush = LengthSpin(2.0, 0.05, 500, 0.5, 2)
        self.paint_brush.valueChanged.connect(lambda _: self.paintBrushChanged.emit())
        self.grow_figure = QCheckBox("Brush can grow the piece")
        self.grow_figure.setChecked(True)
        self.tool_help = hint(TOOL_HELP["pan"])
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow("Color", self.paint_color)
        form.addRow("Brush radius", self.paint_brush)
        form.addRow("", self.grow_figure)
        paint_opts = QWidget()
        paint_opts.setLayout(form)

        # Automatic operations: one row each, on the colors chosen above them.
        self.target = QComboBox()
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow("Work on", self.target)
        target_w = QWidget()
        target_w.setLayout(form)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setVerticalSpacing(2)
        self.spins: dict[str, LengthSpin] = {}
        self.buttons: dict[str, QPushButton] = {}
        row = 0
        for key, title, text, default, area in OPS:
            grid.addWidget(QLabel(f"<b>{title}</b>"), row, 0, 1, 2)
            btn = QPushButton("Apply")
            btn.clicked.connect(lambda _=False, k=key: self._emit(k))
            if default is not None:
                spin = LengthSpin(default, 0.05, 100000 if area else 500, 5 if area else 0.5,
                                  1 if area else 2, area=area)
                grid.addWidget(spin, row + 1, 0)
                self.spins[key] = spin
            grid.addWidget(btn, row + 1, 1)
            grid.addWidget(hint(text), row + 2, 0, 1, 2)
            spacer = QWidget()
            spacer.setFixedHeight(8)
            grid.addWidget(spacer, row + 3, 0)
            self.buttons[key] = btn
            row += 4
        grid.setColumnStretch(0, 1)
        ops_w = QWidget()
        ops_w.setLayout(grid)

        lay = QVBoxLayout(self)
        lay.addWidget(section("Paint by hand", self.tool_box, self.tool_help, paint_opts))
        lay.addWidget(section("Clean up automatically", target_w, ops_w))
        lay.addStretch()
        self.set_palette(())

    def show_tool(self, key: str) -> None:
        """Describe the chosen hand tool."""
        self.tool_help.setText(TOOL_HELP.get(key, TOOL_HELP["pan"]))

    def set_scale(self, mm_per_px: float | None) -> None:
        self.paint_brush.set_scale(mm_per_px)
        for spin in self.spins.values():
            spin.set_scale(mm_per_px)

    def paint_index(self) -> int | None:
        """Palette index of the paint color."""
        return self.paint_color.currentData()

    def set_paint_index(self, index: int) -> None:
        i = self.paint_color.findData(index)
        if i >= 0:
            self.paint_color.setCurrentIndex(i)

    def set_palette(self, palette) -> None:
        # The paint color follows its RGB value, since editing can renumber the palette.
        old = self._palette[self.paint_index()] if (
            self.paint_index() is not None and self.paint_index() < len(self._palette)) else None
        self._palette = tuple(palette)
        self.paint_color.blockSignals(True)
        self.paint_color.clear()
        for i, c in enumerate(palette):
            self.paint_color.addItem(color_icon(c), f"{i + 1}: {hex_color(c)}", i)
        if old is not None and tuple(old) in [tuple(c) for c in palette]:
            self.paint_color.setCurrentIndex([tuple(c) for c in palette].index(tuple(old)))
        self.paint_color.blockSignals(False)
        current = self.target.currentData()
        self.target.blockSignals(True)
        self.target.clear()
        self.target.addItem("All colors", None)
        for i, c in enumerate(palette):
            self.target.addItem(color_icon(c), f"Only {i + 1}: {hex_color(c)}", i)
        idx = self.target.findData(current) if current is not None and current < len(palette) else 0
        self.target.setCurrentIndex(max(0, idx))
        self.target.blockSignals(False)

    def select_target(self, palette_index: int) -> None:
        idx = self.target.findData(palette_index)
        if idx >= 0:
            self.target.setCurrentIndex(idx)

    def _emit(self, key: str):
        spin = self.spins.get(key)
        self.opRequested.emit(key, spin.px_int() if spin else 0, spin.value() if spin else 0.0,
                              self.target.currentData())
