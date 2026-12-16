"""Physical size, sheet, paths, numbers and export."""
from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QLabel, QPushButton, QSpinBox,
                               QVBoxLayout, QWidget)

from ..core.model import Settings
from ..core.resample import METHODS, new_shape
from .widgets import hint, mm_spin, section


class SizePanel(QWidget):
    settingsChanged = Signal(object)  # Settings
    exportRequested = Signal()
    resampleRequested = Signal(float, str)  # factor, method

    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self._settings = settings
        self.shape: tuple[int, int] | None = None

        self.width = mm_spin(settings.width_mm, 10, 5000, 5, 1)
        self.height = mm_spin(0, 1, 100000, 5, 1)
        fit = QPushButton("Fit to sheet")
        fit.clicked.connect(self._fit)
        self.sheet_w = mm_spin(settings.sheet_w_mm, 10, 5000, 10, 1)
        self.sheet_h = mm_spin(settings.sheet_h_mm, 10, 5000, 10, 1)
        self.margin = mm_spin(settings.margin_mm, 0, 500, 1, 1)
        self.info = QLabel()
        self.info.setWordWrap(True)
        form = QFormLayout()
        form.addRow("Figure width", self.width)
        form.addRow("Figure height", self.height)
        form.addRow("", fit)
        form.addRow("Sheet width", self.sheet_w)
        form.addRow("Sheet height", self.sheet_h)
        form.addRow("Margin", self.margin)
        size_box = QWidget()
        size_box.setLayout(form)

        self.min_font = mm_spin(settings.min_font_mm, 1, 200, 0.5, 1)
        self.max_font = mm_spin(settings.max_font_mm, 1, 200, 0.5, 1)
        form = QFormLayout()
        form.addRow("Smallest", self.min_font)
        form.addRow("Largest", self.max_font)
        num_box = QWidget()
        num_box.setLayout(form)

        self.simplify = mm_spin(settings.simplify_mm, 0.0, 5, 0.05, 2)
        self.smooth = QCheckBox("Smooth paths")
        self.smooth.setChecked(settings.smooth)
        self.engrave_outline = QCheckBox("Also engrave the outline")
        self.engrave_outline.setChecked(settings.engrave_outline)
        self.sheet_outline = QCheckBox("Include sheet outline (green, reference only)")
        self.sheet_outline.setChecked(settings.sheet_outline)
        form = QFormLayout()
        form.addRow("Simplify paths", self.simplify)
        form.addRow("", self.smooth)
        form.addRow("", self.engrave_outline)
        form.addRow("", self.sheet_outline)
        cut_box = QWidget()
        cut_box.setLayout(form)

        self.max_px = QSpinBox()
        self.max_px.setRange(200, 8000)
        self.max_px.setSingleStep(100)
        self.max_px.setValue(settings.max_working_px)
        self.max_px.setSuffix(" px")
        form = QFormLayout()
        form.addRow("Open at most", self.max_px)
        res_box = QWidget()
        res_box.setLayout(form)

        self.factor = mm_spin(settings.resample_factor, 0.25, 8, 0.5, 2, " ×")
        self.method = QComboBox()
        for key, label, _ in METHODS:
            self.method.addItem(label, key)
        self.method.setCurrentIndex(max(0, self.method.findData(settings.resample_method)))
        self.resample_info = QLabel()
        resample_btn = QPushButton("Resample now")
        resample_btn.clicked.connect(
            lambda: self.resampleRequested.emit(self.factor.value(), self.method.currentData()))
        form = QFormLayout()
        form.addRow("Factor", self.factor)
        form.addRow("Method", self.method)
        form.addRow("", self.resample_info)
        form.addRow("", resample_btn)
        resample_box = QWidget()
        resample_box.setLayout(form)

        self.export_button = QPushButton("Export…")
        self.export_button.clicked.connect(self.exportRequested)

        lay = QVBoxLayout(self)
        lay.addWidget(section("Size", size_box, self.info,
                              hint("The figure is centered on the sheet in the export.")))
        lay.addWidget(section("Number height", num_box,
                              hint("Numbers are as big as fits in their region, within this "
                                   "range. Numbers that don't fit at the smallest size are red "
                                   "in the previews: merge or remove those small patches.")))
        lay.addWidget(section("Paths", cut_box,
                              hint("Red: cut the outline. Blue: engrave the lines between "
                                   "colors. Black: engrave the numbers.")))
        lay.addWidget(section("Working resolution", res_box,
                              hint("Images are scaled down to this longest side when opened.")))
        lay.addWidget(section("Upscale", resample_box,
                              hint("Works on a finer grid: the image, mask and colors are "
                                   "resampled, so lines get smoother and sizes in px get finer. "
                                   "Pixel blocks makes every pixel an n × n block (factor 3: "
                                   "3 × 3). The other methods interpolate the image, and the "
                                   "mask and color borders are smoothed instead of blocky. "
                                   "Re-applying the colors afterwards uses the smoother image. "
                                   "Can be undone.")))
        lay.addWidget(self.export_button)
        lay.addStretch()

        self.width.valueChanged.connect(self._from_width)
        self.height.valueChanged.connect(self._from_height)
        for w in (self.sheet_w, self.sheet_h, self.margin, self.min_font, self.max_font,
                  self.simplify, self.max_px):
            w.valueChanged.connect(self._emit)
        for w in (self.smooth, self.engrave_outline, self.sheet_outline):
            w.toggled.connect(self._emit)
        self.factor.valueChanged.connect(self._emit)
        self.method.currentIndexChanged.connect(self._emit)
        self.set_image_shape(None)

    # ------------------------------------------------------------ public
    def set_image_shape(self, shape) -> None:
        self.shape = tuple(shape[:2]) if shape is not None else None
        self.height.setEnabled(self.shape is not None)
        self._sync_height()
        self._update_info()

    def set_settings(self, settings: Settings) -> None:
        self._settings = settings
        widgets = (self.width, self.height, self.sheet_w, self.sheet_h, self.margin,
                   self.min_font, self.max_font, self.simplify, self.smooth,
                   self.engrave_outline, self.sheet_outline, self.max_px, self.factor,
                   self.method)
        for w in widgets:
            w.blockSignals(True)
        self.width.setValue(settings.width_mm)
        self.sheet_w.setValue(settings.sheet_w_mm)
        self.sheet_h.setValue(settings.sheet_h_mm)
        self.margin.setValue(settings.margin_mm)
        self.min_font.setValue(settings.min_font_mm)
        self.max_font.setValue(settings.max_font_mm)
        self.simplify.setValue(settings.simplify_mm)
        self.smooth.setChecked(settings.smooth)
        self.engrave_outline.setChecked(settings.engrave_outline)
        self.sheet_outline.setChecked(settings.sheet_outline)
        self.max_px.setValue(settings.max_working_px)
        self.factor.setValue(settings.resample_factor)
        self.method.setCurrentIndex(max(0, self.method.findData(settings.resample_method)))
        for w in widgets:
            w.blockSignals(False)
        self._sync_height()
        self._update_info()

    def settings(self) -> Settings:
        return replace(
            self._settings, width_mm=self.width.value(), sheet_w_mm=self.sheet_w.value(),
            sheet_h_mm=self.sheet_h.value(), margin_mm=self.margin.value(),
            min_font_mm=self.min_font.value(), max_font_mm=self.max_font.value(),
            simplify_mm=self.simplify.value(), smooth=self.smooth.isChecked(),
            engrave_outline=self.engrave_outline.isChecked(),
            sheet_outline=self.sheet_outline.isChecked(), max_working_px=self.max_px.value(),
            resample_factor=self.factor.value(), resample_method=self.method.currentData())

    # ------------------------------------------------------------ internals
    def _ratio(self) -> float:
        h, w = self.shape if self.shape else (1, 1)
        return h / w

    def _sync_height(self):
        self.height.blockSignals(True)
        self.height.setValue(self.width.value() * self._ratio())
        self.height.blockSignals(False)

    def _from_width(self):
        self._sync_height()
        self._emit()

    def _from_height(self):
        self.width.blockSignals(True)
        self.width.setValue(self.height.value() / self._ratio())
        self.width.blockSignals(False)
        self._emit()

    def _fit(self):
        m = 2 * self.margin.value()
        w = min(self.sheet_w.value() - m, (self.sheet_h.value() - m) / self._ratio())
        self.width.setValue(max(10.0, w))

    def _update_info(self):
        w, h = self.width.value(), self.height.value()
        m = 2 * self.margin.value()
        fits = w + m <= self.sheet_w.value() + 1e-6 and h + m <= self.sheet_h.value() + 1e-6
        txt = (f"Figure: {w:.1f} × {h:.1f} mm on a {self.sheet_w.value():.0f} × "
               f"{self.sheet_h.value():.0f} mm sheet")
        if self.shape:
            txt += (f"<br>Image: {self.shape[1]} × {self.shape[0]} px, "
                    f"{w / self.shape[1]:.3f} mm per px")
        if not fits:
            txt += "<br><span style='color:#e03040'><b>Does not fit the sheet with the margin.</b></span>"
        self.info.setText(txt)
        if self.shape:
            h2, w2 = new_shape(self.shape, self.factor.value())
            self.resample_info.setText(f"{self.shape[1]} × {self.shape[0]} → {w2} × {h2} px, "
                                       f"{w / w2:.3f} mm per px")
        else:
            self.resample_info.setText("")

    def _emit(self, *_):
        self._settings = self.settings()
        self._update_info()
        self.settingsChanged.emit(self._settings)
