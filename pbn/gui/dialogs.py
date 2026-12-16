"""Export and display settings dialogs."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QSlider, QSpinBox, QVBoxLayout, QWidget)

from ..core.export import ExportOptions
from ..core.model import hex_color
from ..core.render import ViewStyle
from .widgets import color_icon, hint, pick_color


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
        self.pdf = QCheckBox("Color key to print (A4 PDF)")
        self.pdf.setChecked(True)
        self.mirror = QComboBox()
        self.mirror.addItem("No", "")
        self.mirror.addItem("Left-right", "horizontal")
        self.mirror.addItem("Top-bottom", "vertical")
        self.also_unmirrored = QCheckBox("Also export the unmirrored version")
        self.also_unmirrored.setChecked(True)
        self.mirror.currentIndexChanged.connect(self._mirror_changed)

        form = QFormLayout()
        form.addRow("Folder", dir_row)
        form.addRow("File name", self.name)
        for w in (self.svg, self.dxf, self.png, self.pdf):
            form.addRow("", w)
        form.addRow("Mirror", self.mirror)
        form.addRow("", self.also_unmirrored)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Export")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(hint("All paths are hairlines at real size in mm. Red: cut. Blue: engrave "
                           "lines. Black: engrave numbers. Green: sheet outline, don't output. "
                           "A _colors.txt lists the numbers with their colors, and _colors.pdf is an A4 "
                           "color key with swatches and patch counts to print. Mirrored files "
                           "get a _mirrored suffix; their numbers stay readable, so don't "
                           "flip them in the laser software."))
        lay.addWidget(buttons)
        self._mirror_changed()
        self.resize(560, self.sizeHint().height())

    def _mirror_changed(self, *_):
        self.also_unmirrored.setEnabled(bool(self.mirror.currentData()))

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Export folder", self.dir.text())
        if d:
            self.dir.setText(d)

    def options(self) -> ExportOptions:
        return ExportOptions(svg=self.svg.isChecked(), dxf=self.dxf.isChecked(),
                             previews=self.png.isChecked(), pdf_key=self.pdf.isChecked(), mirror=self.mirror.currentData(),
                             also_unmirrored=self.also_unmirrored.isChecked())


class ColorButton(QPushButton):
    """A button that shows a color and opens a color picker when clicked."""
    colorChanged = Signal(tuple)

    def __init__(self, color, title: str = "Choose color", parent=None):
        super().__init__(parent)
        self._title = title
        self.set_color(color)
        self.clicked.connect(self._pick)

    def color(self) -> tuple:
        return self._color

    def set_color(self, color) -> None:
        self._color = tuple(int(v) for v in color)
        self.setIcon(color_icon(self._color))
        self.setText(hex_color(self._color))

    def _pick(self):
        c = pick_color(self, self._color, self._title)
        if c is not None:
            self.set_color(c)
            self.colorChanged.emit(self._color)


class DisplaySettingsDialog(QDialog):
    """Transparency background and mask appearance. Changes show live; Cancel reverts."""
    styleChanged = Signal(object)

    def __init__(self, style: ViewStyle, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Display settings")
        self._original = style

        self.background = QComboBox()
        self.background.addItem("Checkerboard", "checker")
        self.background.addItem("Solid color", "solid")
        self.color1 = ColorButton(style.bg_color1, "Background color")
        self.color2 = ColorButton(style.bg_color2, "Second checker color")
        self.checker_size = QSpinBox()
        self.checker_size.setRange(1, 500)
        self.checker_size.setSuffix(" px")

        self.mask_color = ColorButton(style.mask_color, "Mask color")
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity_label = QLabel()
        self.opacity_label.setMinimumWidth(40)
        op_row = QHBoxLayout()
        op_row.setContentsMargins(0, 0, 0, 0)
        op_row.addWidget(self.opacity, 1)
        op_row.addWidget(self.opacity_label)
        op_widget = QWidget()
        op_widget.setLayout(op_row)
        self.show_edge = QCheckBox("Show mask edge")
        self.edge_color = ColorButton(style.edge_color, "Mask edge color")

        bg = QFormLayout()
        bg.addRow("Style", self.background)
        bg.addRow("Color", self.color1)
        self._color2_label = QLabel("Second color")
        bg.addRow(self._color2_label, self.color2)
        self._size_label = QLabel("Square size")
        bg.addRow(self._size_label, self.checker_size)
        bg_box = QGroupBox("Transparency (excluded area in the color views)")
        bg_box.setLayout(bg)

        mk = QFormLayout()
        mk.addRow("Color", self.mask_color)
        mk.addRow("Opacity", op_widget)
        mk.addRow("", self.show_edge)
        mk.addRow("Edge color", self.edge_color)
        mk_box = QGroupBox("Mask (Original + mask view)")
        mk_box.setLayout(mk)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel
                                   | QDialogButtonBox.StandardButton.RestoreDefaults)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(
            lambda: self._load(ViewStyle()))

        lay = QVBoxLayout(self)
        lay.addWidget(bg_box)
        lay.addWidget(mk_box)
        lay.addWidget(hint("Square size is in working pixels, so the pattern scales with the "
                           "image. A solid color that is not in your image is easiest to tell "
                           "apart from the figure."))
        lay.addWidget(buttons)

        self._load(style)
        self.background.currentIndexChanged.connect(self._changed)
        self.checker_size.valueChanged.connect(self._changed)
        self.opacity.valueChanged.connect(self._changed)
        self.show_edge.toggled.connect(self._changed)
        for b in (self.color1, self.color2, self.mask_color, self.edge_color):
            b.colorChanged.connect(self._changed)
        self.resize(420, self.sizeHint().height())

    def _load(self, style: ViewStyle) -> None:
        self._loading = True
        self.background.setCurrentIndex(max(0, self.background.findData(style.background)))
        self.color1.set_color(style.bg_color1)
        self.color2.set_color(style.bg_color2)
        self.checker_size.setValue(style.checker_size)
        self.mask_color.set_color(style.mask_color)
        self.opacity.setValue(int(round(style.mask_opacity * 100)))
        self.show_edge.setChecked(style.show_edge)
        self.edge_color.set_color(style.edge_color)
        self._loading = False
        self._changed()

    def view_style(self) -> ViewStyle:
        return ViewStyle(background=self.background.currentData(),
                         bg_color1=self.color1.color(), bg_color2=self.color2.color(),
                         checker_size=self.checker_size.value(), mask_color=self.mask_color.color(),
                         mask_opacity=self.opacity.value() / 100,
                         show_edge=self.show_edge.isChecked(),
                         edge_color=self.edge_color.color())

    def _changed(self, *_):
        checker = self.background.currentData() == "checker"
        for w in (self.color2, self._color2_label, self.checker_size, self._size_label):
            w.setEnabled(checker)
        self.edge_color.setEnabled(self.show_edge.isChecked())
        self.opacity_label.setText(f"{self.opacity.value()} %")
        if not self._loading:
            self.styleChanged.emit(self.view_style())

    def reject(self):
        self.styleChanged.emit(self._original)
        super().reject()
