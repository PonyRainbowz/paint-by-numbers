"""Noise removal / simplification controls. Sizes are in image pixels."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QFormLayout, QGridLayout, QHBoxLayout,
                               QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from ..core.model import hex_color
from .widgets import color_icon, hint, section

# Hand-painting tools for the reduced colors: key, label.
PAINT_TOOLS = [
    ("off", "Off (pan / select)"),
    ("brush", "Brush"),
    ("fix", "Fix brush"),
    ("fill", "Fill patch"),
]

# key, title, explanation, default size in px
TOOLS = [
    ("unnumbered", "Remove patches too small for a number",
     "Fills every patch whose number does not fit at the smallest number height "
     "(Size & export tab) with the surrounding colors.", None),
    ("remove_small", "Remove small patches",
     "Patches narrower than this are filled with the surrounding colors.", 6),
    ("open", "Shrink & grow (open)",
     "Removes thin lines, spurs and narrow bridges thinner than this.", 3),
    ("close", "Grow & shrink (close)",
     "Heals cracks and gaps narrower than this in one color. Pick a color above.", 3),
    ("open_each", "Deflate & inflate each patch",
     "Shrinks and regrows every patch on its own, removing its thin parts. "
     "Gaps are filled from the nearest patch.", 3),
    ("close_each", "Inflate & deflate each patch",
     "Grows and shrinks every patch on its own, filling its notches and cracks. "
     "Overlaps go to the nearest patch. Does not join separate patches.", 3),
    ("majority", "Smooth edges",
     "Each pixel takes the most common color within this width.", 3),
]


class CleanupPanel(QWidget):
    opRequested = Signal(str, int, object)  # tool, size in px, target palette index or None
    paintToolChanged = Signal(str)          # one of PAINT_TOOLS
    paintBrushChanged = Signal(int)         # radius in px
    paintColorChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.mm_per_px: float | None = None
        self._palette: tuple = ()

        # Hand painting.
        self.paint_tools = QButtonGroup(self)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        for i, (key, label) in enumerate(PAINT_TOOLS):
            b = QPushButton(label)
            b.setCheckable(True)
            self.paint_tools.addButton(b, i)
            grid.addWidget(b, i // 2, i % 2)
        self.paint_tools.button(0).setChecked(True)
        self.paint_tools.idClicked.connect(lambda i: self.paintToolChanged.emit(PAINT_TOOLS[i][0]))
        tools_w = QWidget()
        tools_w.setLayout(grid)
        self.paint_color = QComboBox()
        self.paint_color.currentIndexChanged.connect(lambda _: self.paintColorChanged.emit())
        self.paint_brush = QSpinBox()
        self.paint_brush.setRange(1, 500)
        self.paint_brush.setValue(4)
        self.paint_brush.setSuffix(" px")
        self.paint_brush.valueChanged.connect(self.paintBrushChanged)
        self.paint_brush.valueChanged.connect(self._update_mm)
        self.paint_brush_mm = QLabel()
        self.paint_brush_mm.setStyleSheet("color: palette(placeholder-text);")
        brow = QHBoxLayout()
        brow.setContentsMargins(0, 0, 0, 0)
        brow.addWidget(self.paint_brush)
        brow.addWidget(self.paint_brush_mm)
        brow.addStretch()
        bw = QWidget()
        bw.setLayout(brow)
        form = QFormLayout()
        form.addRow("Color", self.paint_color)
        form.addRow("Brush radius", bw)
        paint_opts = QWidget()
        paint_opts.setLayout(form)

        self.target = QComboBox()
        form = QFormLayout()
        form.addRow("Apply to", self.target)
        head = QWidget()
        head.setLayout(form)

        lay = QVBoxLayout(self)
        lay.addWidget(section("Paint by hand", tools_w, paint_opts,
                              hint("Brush paints the color. Fix brush fills what you paint "
                                   "over (holes, specks, ragged edges) with the colors around "
                                   "it. Fill patch gives a whole patch the color; with it, drag "
                                   "from a patch onto another to give it that color. Ctrl+click "
                                   "picks the color under the mouse; clicking a color in the "
                                   "Palette tab chooses it too. Only the figure is painted; "
                                   "the outline is set in the Mask tab. Each stroke can be "
                                   "undone.")))
        lay.addWidget(head)
        self.spins, self.mm_labels, self.buttons = {}, {}, {}
        for key, title, text, default in TOOLS:
            if default is None:
                btn = QPushButton("Apply")
                btn.clicked.connect(lambda _=False, k=key: self.opRequested.emit(k, 0, self.target.currentData()))
                row = QHBoxLayout()
                row.setContentsMargins(0, 0, 0, 0)
                row.addStretch()
                row.addWidget(btn)
                w = QWidget()
                w.setLayout(row)
                lay.addWidget(section(title, w, hint(text)))
                self.buttons[key] = btn
                continue
            spin = QSpinBox()
            spin.setRange(1, 500)
            spin.setValue(default)
            spin.setSuffix(" px")
            mm = QLabel()
            mm.setStyleSheet("color: palette(placeholder-text);")
            btn = QPushButton("Apply")
            btn.clicked.connect(lambda _=False, k=key: self._emit(k))
            spin.valueChanged.connect(self._update_mm)
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(spin)
            row.addWidget(mm)
            row.addStretch()
            row.addWidget(btn)
            w = QWidget()
            w.setLayout(row)
            lay.addWidget(section(title, w, hint(text)))
            self.spins[key], self.mm_labels[key], self.buttons[key] = spin, mm, btn
        lay.addStretch()
        self.target.currentIndexChanged.connect(self._update_enabled)
        self.set_palette(())

    def set_scale(self, mm_per_px: float | None) -> None:
        self.mm_per_px = mm_per_px
        self._update_mm()

    def paint_tool(self) -> str:
        return PAINT_TOOLS[self.paint_tools.checkedId()][0]

    def set_paint_tool(self, key: str) -> None:
        """Check a paint tool without emitting paintToolChanged."""
        i = [k for k, _ in PAINT_TOOLS].index(key)
        self.paint_tools.button(i).setChecked(True)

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
            self.target.addItem(color_icon(c), f"{i + 1}: {hex_color(c)}", i)
        idx = self.target.findData(current) if current is not None and current < len(palette) else 0
        self.target.setCurrentIndex(max(0, idx))
        self.target.blockSignals(False)
        self._update_enabled()

    def select_target(self, palette_index: int) -> None:
        idx = self.target.findData(palette_index)
        if idx >= 0:
            self.target.setCurrentIndex(idx)

    def _update_mm(self, *_):
        self.paint_brush_mm.setText(
            f"≈ {self.paint_brush.value() * self.mm_per_px:.2f} mm" if self.mm_per_px else "")
        for key, spin in self.spins.items():
            text = f"≈ {spin.value() * self.mm_per_px:.2f} mm" if self.mm_per_px else ""
            self.mm_labels[key].setText(text)

    def _update_enabled(self):
        self.buttons["close"].setEnabled(self.target.currentData() is not None)

    def _emit(self, key: str):
        self.opRequested.emit(key, self.spins[key].value(), self.target.currentData())
