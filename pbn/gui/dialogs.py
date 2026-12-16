"""Export dialog."""
from __future__ import annotations

from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                               QHBoxLayout, QLineEdit, QPushButton, QVBoxLayout, QWidget)

from ..core.export import ExportOptions
from .widgets import hint


class ExportDialog(QDialog):
    def __init__(self, directory: str, name: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export")
        self.dir = QLineEdit(directory)
        self.name = QLineEdit(name)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.dir, 1)
        row.addWidget(browse)
        dir_row = QWidget()
        dir_row.setLayout(row)
        self.svg = QCheckBox("SVG")
        self.svg.setChecked(True)
        self.dxf = QCheckBox("DXF (layers CUT, ENGRAVE_LINES, ENGRAVE_NUMBERS, SHEET)")
        self.dxf.setChecked(True)
        self.png = QCheckBox("Preview PNGs and color key")
        self.png.setChecked(True)

        form = QFormLayout()
        form.addRow("Folder", dir_row)
        form.addRow("File name", self.name)
        for w in (self.svg, self.dxf, self.png):
            form.addRow("", w)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Export")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(hint("All paths are hairlines at real size in mm. Red: cut. Blue: engrave "
                           "lines. Black: engrave numbers. Green: sheet outline, don't output. "
                           "A _colors.txt lists the numbers with their colors."))
        lay.addWidget(buttons)
        self.resize(560, self.sizeHint().height())

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Export folder", self.dir.text())
        if d:
            self.dir.setText(d)

    def options(self) -> ExportOptions:
        return ExportOptions(svg=self.svg.isChecked(), dxf=self.dxf.isChecked(),
                             previews=self.png.isChecked())
