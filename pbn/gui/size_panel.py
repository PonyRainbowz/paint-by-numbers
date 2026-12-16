"""Physical size, sheet, paths, numbers and export."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QLabel, QPushButton, QSpinBox,
                               QVBoxLayout, QWidget)

from ..core.fit import best_fit, rotated_size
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
        self.shape: tuple[int, int] | None = None   # figure bounding box (h, w) in px
        self.hull: np.ndarray | None = None          # figure convex hull, px

        self.width = mm_spin(settings.width_mm, 10, 5000, 5, 1)
        self.height = mm_spin(0, 1, 100000, 5, 1)
        self.rotation = mm_spin(settings.rotation_deg, -180, 180, 1, 2, "°")
        self.fit_rotate = QCheckBox("Rotate to fit bigger")
        self.fit_rotate.setChecked(settings.fit_rotate)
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
        form.addRow("Rotation on sheet", self.rotation)
        form.addRow("", self.fit_rotate)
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

        self.simplify = mm_spin(settings.simplify_mm, 0.01, 5, 0.05, 2)
        self.smooth = QCheckBox("Smooth out the pixel steps")
        self.smooth.setChecked(settings.smooth)
        self.smooth_px = mm_spin(settings.smooth_px, 0.2, 20, 0.25, 2, " px")
        self.curves = QCheckBox("Curves in the laser files")
        self.curves.setChecked(settings.curves)
        self.join_lines = QCheckBox("Join engraved lines into long strokes")
        self.join_lines.setChecked(settings.join_lines)
        self.dxf_curves = QComboBox()
        self.dxf_curves.addItem("Splines", "spline")
        self.dxf_curves.addItem("Polylines (short straight pieces)", "polyline")
        self.dxf_curves.setCurrentIndex(max(0, self.dxf_curves.findData(settings.dxf_curves)))
        self.engrave_outline = QCheckBox("Also engrave the outline")
        self.engrave_outline.setChecked(settings.engrave_outline)
        self.sheet_outline = QCheckBox("Include sheet outline (green, reference only)")
        self.sheet_outline.setChecked(settings.sheet_outline)
        form = QFormLayout()
        form.addRow("", self.smooth)
        form.addRow("Smoothing", self.smooth_px)
        form.addRow("Path tolerance", self.simplify)
        form.addRow("", self.curves)
        form.addRow("DXF curves as", self.dxf_curves)
        form.addRow("", self.join_lines)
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
                              hint("The size is that of the figure itself, not the whole image. "
                                   "In the export the figure is rotated clockwise by the set "
                                   "angle and centered on the sheet. Fit to sheet makes it as "
                                   "big as the sheet allows, trying every angle when Rotate to "
                                   "fit bigger is on.")))
        lay.addWidget(section("Number height", num_box,
                              hint("Numbers are as big as fits in their region, within this "
                                   "range. Numbers that don't fit at the smallest size are red "
                                   "in the previews: merge or remove those small patches.")))
        lay.addWidget(section("Paths", cut_box,
                              hint("Red: cut the outline. Blue: engrave the lines between "
                                   "colors. Black: engrave the numbers."),
                              hint("Smoothing blurs each line along its length, so the pixel "
                                   "steps disappear; raise it for upscaled pixel blocks (about "
                                   "the block size). Path tolerance is how far the laser paths "
                                   "may stray from the smoothed lines. Curves and long strokes "
                                   "let the laser move without stopping at every point.")))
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
                  self.simplify, self.max_px, self.rotation, self.smooth_px):
            w.valueChanged.connect(self._emit)
        for w in (self.smooth, self.engrave_outline, self.sheet_outline, self.fit_rotate,
                  self.curves, self.join_lines):
            w.toggled.connect(self._emit)
        self.dxf_curves.currentIndexChanged.connect(self._emit)
        self.smooth.toggled.connect(self._update_path_widgets)
        self.curves.toggled.connect(self._update_path_widgets)
        self._update_path_widgets()
        self.factor.valueChanged.connect(self._emit)
        self.method.currentIndexChanged.connect(self._emit)
        self.set_figure(None, None)

    # ------------------------------------------------------------ public
    def set_figure(self, shape, hull) -> None:
        """The figure's bounding box (h, w) and convex hull in px, or None without an image."""
        self.shape = tuple(shape[:2]) if shape is not None else None
        self.hull = hull
        self.height.setEnabled(self.shape is not None)
        self._sync_height()
        self._update_info()

    def set_settings(self, settings: Settings) -> None:
        self._settings = settings
        widgets = (self.width, self.height, self.rotation, self.fit_rotate, self.sheet_w, self.sheet_h, self.margin,
                   self.min_font, self.max_font, self.simplify, self.smooth,
                   self.engrave_outline, self.sheet_outline, self.max_px, self.factor,
                   self.method, self.smooth_px, self.curves, self.join_lines, self.dxf_curves)
        for w in widgets:
            w.blockSignals(True)
        self.width.setValue(settings.width_mm)
        self.rotation.setValue(settings.rotation_deg)
        self.fit_rotate.setChecked(settings.fit_rotate)
        self.sheet_w.setValue(settings.sheet_w_mm)
        self.sheet_h.setValue(settings.sheet_h_mm)
        self.margin.setValue(settings.margin_mm)
        self.min_font.setValue(settings.min_font_mm)
        self.max_font.setValue(settings.max_font_mm)
        self.simplify.setValue(settings.simplify_mm)
        self.smooth.setChecked(settings.smooth)
        self.smooth_px.setValue(settings.smooth_px)
        self.curves.setChecked(settings.curves)
        self.join_lines.setChecked(settings.join_lines)
        self.dxf_curves.setCurrentIndex(max(0, self.dxf_curves.findData(settings.dxf_curves)))
        self.engrave_outline.setChecked(settings.engrave_outline)
        self.sheet_outline.setChecked(settings.sheet_outline)
        self.max_px.setValue(settings.max_working_px)
        self.factor.setValue(settings.resample_factor)
        self.method.setCurrentIndex(max(0, self.method.findData(settings.resample_method)))
        for w in widgets:
            w.blockSignals(False)
        self._update_path_widgets()
        self._sync_height()
        self._update_info()

    def settings(self) -> Settings:
        return replace(
            self._settings, width_mm=self.width.value(), rotation_deg=self.rotation.value(),
            fit_rotate=self.fit_rotate.isChecked(), sheet_w_mm=self.sheet_w.value(),
            sheet_h_mm=self.sheet_h.value(), margin_mm=self.margin.value(),
            min_font_mm=self.min_font.value(), max_font_mm=self.max_font.value(),
            simplify_mm=self.simplify.value(), smooth=self.smooth.isChecked(),
            smooth_px=self.smooth_px.value(), curves=self.curves.isChecked(),
            join_lines=self.join_lines.isChecked(), dxf_curves=self.dxf_curves.currentData(),
            engrave_outline=self.engrave_outline.isChecked(),
            sheet_outline=self.sheet_outline.isChecked(), max_working_px=self.max_px.value(),
            resample_factor=self.factor.value(), resample_method=self.method.currentData())

    # ------------------------------------------------------------ internals
    def _update_path_widgets(self, *_):
        smooth = self.smooth.isChecked()
        self.smooth_px.setEnabled(smooth)
        self.curves.setEnabled(smooth)  # curves need smoothed lines; pixel steps stay straight
        self.dxf_curves.setEnabled(smooth and self.curves.isChecked())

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

    def _footprint(self) -> tuple[float, float]:
        """Size (mm) of the rotated figure's bounding box on the sheet."""
        w, h = self.width.value(), self.height.value()
        if self.hull is None or not self.shape:
            return w, h
        fw, fh = rotated_size(self.hull, self.rotation.value())
        mm = w / self.shape[1]
        return fw * mm, fh * mm

    def _fit(self):
        aw = self.sheet_w.value() - 2 * self.margin.value()
        ah = self.sheet_h.value() - 2 * self.margin.value()
        if self.hull is None or not self.shape:
            self.width.setValue(max(10.0, min(aw, ah / self._ratio())))
            return
        angle, mm = best_fit(self.hull, aw, ah, self.fit_rotate.isChecked())
        if not self.fit_rotate.isChecked():
            angle = self.rotation.value()  # keep a hand-set angle
            fw, fh = rotated_size(self.hull, angle)
            mm = min(aw / fw, ah / fh)
        # Round down so the rounded width still fits.
        width = math.floor(mm * self.shape[1] * 10) / 10
        for w in (self.width, self.rotation):
            w.blockSignals(True)
        self.rotation.setValue(angle)
        self.width.setValue(max(10.0, width))
        for w in (self.width, self.rotation):
            w.blockSignals(False)
        self._sync_height()
        self._emit()

    def _update_info(self):
        w, h = self.width.value(), self.height.value()
        fw, fh = self._footprint()
        m = 2 * self.margin.value()
        fits = fw + m <= self.sheet_w.value() + 1e-6 and fh + m <= self.sheet_h.value() + 1e-6
        txt = f"Figure: {w:.1f} × {h:.1f} mm"
        if self.rotation.value():
            txt += f", rotated: {fw:.1f} × {fh:.1f} mm"
        txt += f" on a {self.sheet_w.value():.0f} × {self.sheet_h.value():.0f} mm sheet"
        if self.shape:
            txt += (f"<br>Figure: {self.shape[1]} × {self.shape[0]} px, "
                    f"{w / self.shape[1]:.3f} mm per px")
        if not fits:
            txt += "<br><span style='color:#e03040'><b>Does not fit the sheet with the margin.</b></span>"
        self.info.setText(txt)
        if self.shape:
            h2, w2 = new_shape(self.shape, self.factor.value())
            self.resample_info.setText(f"Figure {self.shape[1]} × {self.shape[0]} → "
                                       f"{w2} × {h2} px, {w / w2:.3f} mm per px")
        else:
            self.resample_info.setText("")

    def _emit(self, *_):
        self._settings = self.settings()
        self._update_info()
        self.settingsChanged.emit(self._settings)
