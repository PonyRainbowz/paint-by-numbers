"""Mask controls: optionally cut the piece out of the image.

The brush and wand are tools in the tool bar above the image; this panel holds their
settings and the operations on the whole mask. Sizes are in mm.
"""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QCheckBox, QFormLayout, QHBoxLayout, QLabel, QPushButton,
                               QSpinBox, QVBoxLayout, QWidget)

from .widgets import LengthSpin, hint, section

# What each hand tool does, shown under the tool buttons for the chosen tool.
TOOL_HELP = {
    "pan": "Choose a tool to change the mask by hand.",
    "mask_brush": "Drag with the left button to paint into the piece, with the right button "
                  "to paint out of it.",
    "wand": "Click to add an area of similar color to the piece, right-click to remove it, "
            "for instance background enclosed between spokes.",
}

# key, title, explanation, default size in mm
OPS = [
    ("keep_largest", "Keep largest piece",
     "Drops everything not connected to the main piece (e.g. a signature).", None),
    ("fill_holes", "Fill holes",
     "Fills holes in the piece narrower than this.", 12.0),
    ("open", "Remove thin parts",
     "Removes parts of the piece thinner than this; they would break off.", 4.0),
    ("close", "Fill notches",
     "Fills notches and narrow gaps in the outline.", 4.0),
]


class MaskPanel(QWidget):
    autoRequested = Signal(int)           # tolerance
    brushChanged = Signal()
    opRequested = Signal(str, int, float)  # op, size in px, size in mm
    resetRequested = Signal()
    invertRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.status = QLabel()
        self.status.setWordWrap(True)

        # Automatic background removal.
        self.auto_tol = QSpinBox()
        self.auto_tol.setRange(1, 255)
        self.auto_tol.setValue(40)
        auto = QPushButton("Remove background")
        auto.clicked.connect(lambda: self.autoRequested.emit(self.auto_tol.value()))
        reset = QPushButton("Use the whole image")
        reset.clicked.connect(self.resetRequested)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Tolerance"))
        row.addWidget(self.auto_tol)
        row.addStretch()
        row.addWidget(auto)
        auto_w = QWidget()
        auto_w.setLayout(row)

        self.brush = LengthSpin(5.0, 0.1, 500, 0.5, 1)
        self.brush.valueChanged.connect(lambda _: self.brushChanged.emit())
        self.wand_tol = QSpinBox()
        self.wand_tol.setRange(0, 255)
        self.wand_tol.setValue(30)
        self.contiguous = QCheckBox("Connected area only")
        self.contiguous.setChecked(True)
        self.tool_box = QWidget()  # the main window adds the tool buttons
        QHBoxLayout(self.tool_box).setContentsMargins(0, 0, 0, 0)
        form = QFormLayout()
        form.addRow("Brush radius", self.brush)
        form.addRow("Wand tolerance", self.wand_tol)
        form.addRow("", self.contiguous)
        opts = QWidget()
        opts.setLayout(form)

        lay = QVBoxLayout(self)
        lay.addWidget(self.status)
        lay.addWidget(section("Automatic", auto_w, reset,
                              hint("Remove background drops everything with the color of the "
                                   "image border that connects to the border. Enclosed "
                                   "background (e.g. between spokes) needs the wand. Use the "
                                   "whole image undoes all masking.")))
        self.tool_help = hint(TOOL_HELP["pan"])
        lay.addWidget(section("By hand", self.tool_box, self.tool_help, opts,
                              hint("Parts outside the piece are dimmed.")))

        self.spins: dict[str, LengthSpin] = {}
        for key, title, text, default in OPS:
            btn = QPushButton("Apply")
            btn.clicked.connect(lambda _=False, k=key: self._emit(k))
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            if default is not None:
                spin = LengthSpin(default, 0.1, 500, 0.5, 1)
                row.addWidget(spin)
                self.spins[key] = spin
            row.addStretch()
            row.addWidget(btn)
            w = QWidget()
            w.setLayout(row)
            lay.addWidget(section(title, w, hint(text)))

        invert = QPushButton("Invert the mask")
        invert.clicked.connect(self.invertRequested)
        lay.addWidget(invert)
        lay.addStretch()

    def show_tool(self, key: str) -> None:
        """Describe the chosen hand tool."""
        self.tool_help.setText(TOOL_HELP.get(key, TOOL_HELP["pan"]))

    def set_scale(self, mm_per_px: float | None) -> None:
        self.brush.set_scale(mm_per_px)
        for spin in self.spins.values():
            spin.set_scale(mm_per_px)

    def set_mask_info(self, included: float | None, size: str | None = None) -> None:
        """Share of the image in the piece (0..1) and its size, or None without an image."""
        if included is None:
            self.status.setText("")
            return
        if included >= 0.9999:
            text = "<b>No mask:</b> the whole image is the piece"
        else:
            text = f"<b>Masked:</b> the piece is {included * 100:.0f}% of the image"
        if size:
            text += f", {size} (set in the Size step)"
        self.status.setText(text + ".")

    def _emit(self, key: str):
        spin = self.spins.get(key)
        self.opRequested.emit(key, spin.px_int() if spin else 0, spin.value() if spin else 0.0)
