"""Mask controls: choose which parts of the image are part of the cut-out figure."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QFormLayout, QGridLayout, QHBoxLayout,
                               QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from .widgets import hint, section

# key, label
TOOLS = [
    ("pan", "Pan / zoom"),
    ("brush_exclude", "Brush: paint out"),
    ("brush_include", "Brush: paint in"),
    ("wand_exclude", "Wand: remove area"),
    ("wand_include", "Wand: add area"),
]

# key, title, explanation, default size in px
OPS = [
    ("keep_largest", "Keep largest piece",
     "Drops everything not connected to the main figure (e.g. a signature).", None),
    ("fill_holes", "Fill holes",
     "Fills holes in the figure narrower than this.", 20),
    ("open", "Remove thin parts",
     "Removes parts of the figure thinner than this; they would break off the plywood.", 6),
    ("close", "Fill notches",
     "Fills notches and narrow gaps in the outline.", 6),
]


class MaskPanel(QWidget):
    autoRequested = Signal(int)           # tolerance
    toolChanged = Signal(str)
    brushChanged = Signal(int)            # radius in px
    opRequested = Signal(str, int)        # op, size in px
    resetRequested = Signal()
    invertRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.mm_per_px: float | None = None

        # Automatic background removal.
        self.auto_tol = QSpinBox()
        self.auto_tol.setRange(1, 255)
        self.auto_tol.setValue(40)
        auto = QPushButton("Remove background")
        auto.clicked.connect(lambda: self.autoRequested.emit(self.auto_tol.value()))
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Tolerance"))
        row.addWidget(self.auto_tol)
        row.addStretch()
        row.addWidget(auto)
        auto_w = QWidget()
        auto_w.setLayout(row)

        # Tools.
        self.tools = QButtonGroup(self)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        for i, (key, label) in enumerate(TOOLS):
            b = QPushButton(label)
            b.setCheckable(True)
            b.setProperty("tool", key)
            self.tools.addButton(b, i)
            if i == 0:  # Pan spans the first row; the rest go below it.
                grid.addWidget(b, 0, 0, 1, 2)
            else:
                grid.addWidget(b, 1 + (i - 1) // 2, (i - 1) % 2)
        self.tools.button(0).setChecked(True)
        self.tools.idClicked.connect(lambda i: self.toolChanged.emit(TOOLS[i][0]))
        tools_w = QWidget()
        tools_w.setLayout(grid)

        self.brush = QSpinBox()
        self.brush.setRange(1, 500)
        self.brush.setValue(12)
        self.brush.setSuffix(" px")
        self.brush.valueChanged.connect(self.brushChanged)
        self.brush_mm = QLabel()
        self.wand_tol = QSpinBox()
        self.wand_tol.setRange(0, 255)
        self.wand_tol.setValue(30)
        self.contiguous = QCheckBox("Connected area only")
        self.contiguous.setChecked(True)
        form = QFormLayout()
        brow = QHBoxLayout()
        brow.setContentsMargins(0, 0, 0, 0)
        brow.addWidget(self.brush)
        brow.addWidget(self.brush_mm)
        brow.addStretch()
        bw = QWidget()
        bw.setLayout(brow)
        form.addRow("Brush radius", bw)
        form.addRow("Wand tolerance", self.wand_tol)
        form.addRow("", self.contiguous)
        opts = QWidget()
        opts.setLayout(form)

        lay = QVBoxLayout(self)
        lay.addWidget(section("Automatic", auto_w,
                              hint("Removes the background around the figure: everything with "
                                   "the color of the image border that connects to the border. "
                                   "Enclosed background (e.g. between spokes) needs the wand.")))
        lay.addWidget(section("Paint", tools_w, opts,
                              hint("Excluded parts are dimmed in the Original view. Brush: drag. "
                                   "Wand: click. Middle-drag pans in any tool. "
                                   "Hold Ctrl/Shift while clicking with the wand to do the "
                                   "opposite.")))

        self.spins, self.mm_labels = {}, {}
        for key, title, text, default in OPS:
            btn = QPushButton("Apply")
            btn.clicked.connect(lambda _=False, k=key: self._emit(k))
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            if default is not None:
                spin = QSpinBox()
                spin.setRange(1, 500)
                spin.setValue(default)
                spin.setSuffix(" px")
                mm = QLabel()
                mm.setStyleSheet("color: palette(placeholder-text);")
                spin.valueChanged.connect(self._update_mm)
                row.addWidget(spin)
                row.addWidget(mm)
                self.spins[key], self.mm_labels[key] = spin, mm
            row.addStretch()
            row.addWidget(btn)
            w = QWidget()
            w.setLayout(row)
            lay.addWidget(section(title, w, hint(text)))

        reset = QPushButton("Include everything")
        reset.clicked.connect(self.resetRequested)
        invert = QPushButton("Invert")
        invert.clicked.connect(self.invertRequested)
        row = QHBoxLayout()
        row.addWidget(reset)
        row.addWidget(invert)
        lay.addLayout(row)
        lay.addStretch()
        self._update_mm()

    def tool(self) -> str:
        return TOOLS[self.tools.checkedId()][0]

    def set_scale(self, mm_per_px: float | None) -> None:
        self.mm_per_px = mm_per_px
        self._update_mm()

    def _update_mm(self):
        def mm(px):
            return f"≈ {px * self.mm_per_px:.1f} mm" if self.mm_per_px else ""
        for key, spin in self.spins.items():
            self.mm_labels[key].setText(mm(spin.value()))
        self.brush_mm.setText(mm(2 * self.brush.value()).replace("≈", "⌀"))

    def _emit(self, key: str):
        spin = self.spins.get(key)
        self.opRequested.emit(key, spin.value() if spin else 0)
