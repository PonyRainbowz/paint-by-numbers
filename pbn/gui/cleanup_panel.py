"""Noise removal / simplification controls. Sizes are in image pixels."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QComboBox, QFormLayout, QHBoxLayout, QLabel, QPushButton,
                               QSpinBox, QVBoxLayout, QWidget)

from ..core.model import hex_color
from .widgets import color_icon, hint, section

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

    def __init__(self, parent=None):
        super().__init__(parent)
        self.mm_per_px: float | None = None
        self.target = QComboBox()
        form = QFormLayout()
        form.addRow("Apply to", self.target)
        head = QWidget()
        head.setLayout(form)

        lay = QVBoxLayout(self)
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

    def set_palette(self, palette) -> None:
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

    def _update_mm(self):
        for key, spin in self.spins.items():
            text = f"≈ {spin.value() * self.mm_per_px:.2f} mm" if self.mm_per_px else ""
            self.mm_labels[key].setText(text)

    def _update_enabled(self):
        self.buttons["close"].setEnabled(self.target.currentData() is not None)

    def _emit(self, key: str):
        self.opRequested.emit(key, self.spins[key].value(), self.target.currentData())
