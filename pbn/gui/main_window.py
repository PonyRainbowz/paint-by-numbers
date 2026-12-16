"""Main application window: wires panels, canvas, history and worker tasks."""
from __future__ import annotations

import json
import math
import os

import numpy as np
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QComboBox, QDockWidget, QFileDialog, QLabel, QListWidget,
                               QMainWindow, QMenu, QMessageBox, QScrollArea, QTabWidget,
                               QToolBar)

from ..core import cleanup, paint, pipeline, quantize, render, resample
from ..core import vector as vec
from ..core import mask as masks
from ..core.export import export, placement, write_color_key
from ..core.fit import figure_box, figure_hull
from ..core.history import History
from ..core.model import EXCLUDED, DocumentState, Settings, hex_color
from ..core.project_io import load_project, save_project
from ..core.vectorize import remove_unnumberable
from . import workers
from .canvas import BRUSH, CLICK, PAN, ImageCanvas
from .cleanup_panel import CleanupPanel
from .dialogs import DisplaySettingsDialog, ExportDialog
from .mask_panel import MaskPanel
from .palette_panel import PalettePanel
from .quantize_panel import QuantizePanel
from .size_panel import SizePanel
from .vector_panel import VectorPanel

VIEWS = [
    ("original", "Original + mask"),
    ("quantized", "Reduced colors"),
    ("numbers", "Paint by numbers"),
    ("painted", "Painted preview"),
]
MAX_PREVIEW_PX = 4000  # longest side of the vector previews


def preview_scale(shape) -> float:
    """Preview pixels per working pixel for the vector views."""
    return min(2.0, MAX_PREVIEW_PX / max(shape[:2]))
IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.gif *.tif *.tiff *.webp)"
PROJECT_FILTER = "Paint by numbers project (*.pbn)"
APP = "Paint by numbers"


def _drawing_key(state: DocumentState, s: Settings):
    return (id(state.labels), id(state.vector), s.width_mm, s.simplify_mm, s.smooth, s.smooth_px, s.min_font_mm, s.max_font_mm)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP)
        self.resize(1500, 950)
        self.settings = Settings()
        self.view_style = self._load_view_style()
        self.history = History()
        self.source_path: str | None = None
        self.project_path: str | None = None
        self._tasks: set = set()
        self._busy = 0
        self._highlight: int | None = None
        # Vector drawing of the current state, built in the background.
        self._drawing = None          # (key, labels, Drawing)
        self._figure = None           # (figure mask array, box, hull), cached per array
        self._drawing_task = None
        self._drawing_timer = QTimer(self)
        self._drawing_timer.setSingleShot(True)
        self._drawing_timer.setInterval(250)
        self._drawing_timer.timeout.connect(self._build_drawing)

        self.canvas = ImageCanvas()
        self.setCentralWidget(self.canvas)
        self.canvas.clicked.connect(self._canvas_click)
        self.canvas.contextRequested.connect(self._canvas_menu)
        self.canvas.hovered.connect(self._hover)
        self.canvas.stroked.connect(self._stroke)
        self.canvas.dragged.connect(self._canvas_drag)
        self.canvas.drag_color = self._color_at

        # Left: mask, color reduction and cleanup.
        self.mask_panel = MaskPanel()
        self.quantize_panel = QuantizePanel()
        self.cleanup_panel = CleanupPanel()
        self.vector_panel = VectorPanel()
        left = QTabWidget()
        left.addTab(self._scroll(self.mask_panel), "1. Mask")
        left.addTab(self._scroll(self.quantize_panel), "2. Colors")
        left.addTab(self._scroll(self.cleanup_panel), "3. Clean up")
        left.addTab(self._scroll(self.vector_panel), "4. Vector")
        self.left_tabs = left
        self._dock("Image", left, Qt.DockWidgetArea.LeftDockWidgetArea)

        # Right: size & export, palette, history.
        self.size_panel = SizePanel(self.settings)
        self.palette_panel = PalettePanel()
        self.history_list = QListWidget()
        self.history_list.currentRowChanged.connect(self._history_jump)
        right = QTabWidget()
        right.addTab(self._scroll(self.size_panel), "5. Size && export")
        right.addTab(self.palette_panel, "Palette")
        right.addTab(self.history_list, "History")
        self._dock("Output", right, Qt.DockWidgetArea.RightDockWidgetArea)

        self.mask_panel.autoRequested.connect(self._auto_mask)
        self.mask_panel.toolChanged.connect(self._tool_changed)
        self.mask_panel.brushChanged.connect(self._brush_changed)
        self.mask_panel.opRequested.connect(self._mask_op)
        self.mask_panel.resetRequested.connect(
            lambda: self._set_mask("Include everything", lambda m: np.ones_like(m)))
        self.mask_panel.invertRequested.connect(lambda: self._set_mask("Invert mask", lambda m: ~m))
        self.quantize_panel.applyRequested.connect(self._quantize)
        self.quantize_panel.pickToggled.connect(self._pick_toggled)
        self.cleanup_panel.opRequested.connect(self._cleanup)
        self.cleanup_panel.paintToolChanged.connect(self._paint_tool_changed)
        self.cleanup_panel.paintBrushChanged.connect(lambda _: self._update_brush())
        self.cleanup_panel.paintColorChanged.connect(self._update_brush)
        self.vector_panel.vectorizeRequested.connect(self._vectorize)
        self.vector_panel.opRequested.connect(self._vector_op)
        self.vector_panel.toolChanged.connect(self._vector_tool_changed)
        self.vector_panel.brushChanged.connect(self._update_brush)
        self.palette_panel.recolorRequested.connect(self._recolor_palette)
        self.palette_panel.mergeRequested.connect(self._merge_palette)
        self.palette_panel.selected.connect(self._palette_selected)
        self.size_panel.settingsChanged.connect(self._settings_changed)
        self.size_panel.exportRequested.connect(self.export)
        self.size_panel.resampleRequested.connect(self._resample)

        self._build_actions()
        self.status = QLabel()
        self.statusBar().addPermanentWidget(self.status)
        self.patch_count = QLabel()  # always visible: patches to paint
        self.patch_count.setStyleSheet("font-weight: bold; padding: 0 8px;")
        self.statusBar().addPermanentWidget(self.patch_count)
        self._brush_changed(self.mask_panel.brush.value())
        self._refresh()

    # ------------------------------------------------------------ layout helpers
    def _scroll(self, w):
        s = QScrollArea()
        s.setWidget(w)
        s.setWidgetResizable(True)
        s.setMinimumWidth(340)
        return s

    def _dock(self, title, widget, area):
        d = QDockWidget(title, self)
        d.setWidget(widget)
        d.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable
                      | QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        self.addDockWidget(area, d)
        return d

    def _build_actions(self):
        def act(text, slot, shortcut=None, menu=None):
            a = QAction(text, self)
            a.triggered.connect(slot)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            if menu is not None:
                menu.addAction(a)
            return a

        m = self.menuBar().addMenu("&File")
        act("Open image…", self.open_image, QKeySequence.StandardKey.Open, m)
        act("Open project…", self.open_project, "Ctrl+Shift+O", m)
        act("Save project", self.save_project, QKeySequence.StandardKey.Save, m)
        act("Save project as…", lambda: self.save_project(ask=True), "Ctrl+Shift+S", m)
        m.addSeparator()
        self.export_action = act("Export…", self.export, "Ctrl+E", m)
        self.key_pdf_action = act("Save color key PDF (A4)…", self.save_color_key, "Ctrl+P", m)
        m.addSeparator()
        act("Quit", self.close, QKeySequence.StandardKey.Quit, m)

        m = self.menuBar().addMenu("&Edit")
        self.undo_action = act("Undo", self.undo, QKeySequence.StandardKey.Undo, m)
        self.redo_action = act("Redo", self.redo, "Ctrl+Shift+Z", m)
        self.redo_action.setShortcuts([QKeySequence("Ctrl+Shift+Z"), QKeySequence("Ctrl+Y")])
        m.addSeparator()
        act("Smaller brush", lambda: self._scale_brush(1 / 1.25), "[", m)
        act("Bigger brush", lambda: self._scale_brush(1.25), "]", m)

        m = self.menuBar().addMenu("&View")
        act("Fit to window", self.canvas.fit, "F", m)
        act("Clear highlight", self._clear_highlight, "Esc", m)
        act("Display settings…", self.display_settings, None, m)
        m.addSeparator()
        tb = QToolBar("View")
        tb.setMovable(False)
        self.addToolBar(tb)
        tb.addAction(self.undo_action)
        tb.addAction(self.redo_action)
        tb.addSeparator()
        tb.addWidget(QLabel(" View: "))
        self.view = QComboBox()
        for i, (key, label) in enumerate(VIEWS):
            self.view.addItem(label, key)
            act(label, lambda _=False, i=i: self.view.setCurrentIndex(i), str(i + 1), m)
        self.view.currentIndexChanged.connect(self._update_canvas)
        tb.addWidget(self.view)
        tb.addSeparator()
        tb.addAction(self.export_action)

    # ------------------------------------------------------------ state
    @property
    def state(self) -> DocumentState | None:
        return self.history.current

    @property
    def source(self) -> np.ndarray | None:
        """The working image of the current state (resampling changes it)."""
        s = self.state
        return s.source if s is not None else None

    def figure(self):
        """(box, hull) of the figure in px: the colored pixels, else the mask, else the image."""
        s = self.state
        if s is None or self.source is None:
            return None
        use_labels = self._has_labels()
        arr = s.labels if use_labels else (s.mask if s.mask is not None else self.source)
        if self._figure is None or self._figure[0] is not arr:
            if use_labels:
                m = np.asarray(arr) != EXCLUDED
            elif s.mask is not None:
                m = np.asarray(arr)
            else:
                m = np.ones(self.source.shape[:2], bool)
            self._figure = (arr, figure_box(m), figure_hull(m))
        return self._figure[1], self._figure[2]

    def mm_per_px(self) -> float | None:
        f = self.figure()
        if f is None:
            return None
        x0, _, x1, _ = f[0]
        return self.settings.mm_per_px(x1 - x0)

    def _commit(self, state: DocumentState) -> None:
        self.history.push(state)
        self._refresh()

    def _refresh(self):
        s = self.state
        has_labels = s is not None and s.labels is not None and len(s.palette) > 0
        self.palette_panel.set_state(
            s.labels if has_labels else None, s.palette if s else (),
            s.vector.patch_counts(len(s.palette)) if has_labels and s.vector is not None else None)
        self.patch_count.setText(self.palette_panel.total.text().replace("<b>", "").replace(
            "</b>", "") if has_labels else "")
        self.cleanup_panel.set_palette(s.palette if s else ())
        self.vector_panel.set_palette(s.palette if s else ())
        vector_stage = pipeline.stage(s) == "vector"
        self.vector_panel.set_stage(has_labels, vector_stage,
                                    len(s.vector.faces) if vector_stage else 0)
        if vector_stage and self._paint_active():
            self.cleanup_panel.paint_tools.button(0).click()
        if vector_stage and self.mask_panel.tool() != "pan":
            self.mask_panel.tools.button(0).click()
        for i in range(3):  # pixel steps are locked while there are shapes
            self.left_tabs.widget(i).setEnabled(not vector_stage)
            self.left_tabs.setTabToolTip(i, "Undo Vectorize to change the pixels"
                                         if vector_stage else "")
        self.cleanup_panel.set_scale(self.mm_per_px())
        self.mask_panel.set_scale(self.mm_per_px())
        if self._highlight is not None and (s is None or self._highlight >= len(s.palette)):
            self._highlight = None
        self.history_list.blockSignals(True)
        self.history_list.clear()
        for st in self.history.states:
            self.history_list.addItem(st.description or "(step)")
        self.history_list.setCurrentRow(self.history.index)
        self.history_list.blockSignals(False)
        self.undo_action.setEnabled(self.history.can_undo())
        self.redo_action.setEnabled(self.history.can_redo())
        self.export_action.setEnabled(has_labels)
        self.key_pdf_action.setEnabled(has_labels)
        self.size_panel.export_button.setEnabled(has_labels)
        f = self.figure()
        if f is None:
            self.size_panel.set_figure(None, None)
        else:
            x0, y0, x1, y1 = f[0]
            self.size_panel.set_figure((y1 - y0, x1 - x0), f[1])
        title = os.path.basename(self.project_path or self.source_path or "")
        self.setWindowTitle(f"{APP} — {title}" if title else APP)
        self._update_canvas()

    def _has_labels(self) -> bool:
        s = self.state
        return s is not None and s.labels is not None and len(s.palette) > 0

    def _update_canvas(self):
        s = self.state
        mode = self.view.currentData()
        if self.source is None or s is None:
            self.canvas.set_image(None)
            return
        if mode == "original" or not self._has_labels():
            self.canvas.set_image(render.render_mask(self.source, s.mask, self.view_style))
            return
        labels = np.asarray(s.labels)
        scale = preview_scale(labels.shape)
        if mode in ("numbers", "painted"):
            d = self.drawing()
            if d is not None:
                img = render.render_drawing(d, labels, s.palette, self.mm_per_px(), scale,
                                            colored=mode == "painted", highlight=self._highlight,
                                            style=self.view_style, fill=self._fine_labels(scale))
                self.canvas.set_image(img, scale)
                return
            self._request_drawing()
        if s.vector is not None:
            # The shapes drawn at preview resolution, so their edges stay smooth.
            fine = self._fine_labels(scale)
            img = render.render_labels(fine, s.palette, self.view_style, scale)
            if self._highlight is not None:
                sel = fine == self._highlight
                img[sel] = (img[sel] * 0.4 + np.array([255, 200, 0]) * 0.6).astype(np.uint8)
            self.canvas.set_image(img, scale)
            return
        img = render.render_labels(labels, s.palette, self.view_style)
        if self._highlight is not None:
            sel = labels == self._highlight
            img[sel] = (img[sel] * 0.4 + np.array([255, 200, 0]) * 0.6).astype(np.uint8)
        self.canvas.set_image(img)

    def _fine_labels(self, scale: float):
        """The shapes rasterized at `scale` (cached per shapes), or None without shapes."""
        s = self.state
        if s is None or s.vector is None:
            return None
        key = (id(s.vector), scale)
        if getattr(self, "_fine", (None, None))[0] != key:
            self._fine = (key, vec.rasterize(s.vector, scale))
        return self._fine[1]

    # ------------------------------------------------------------ display settings
    @staticmethod
    def _load_view_style() -> render.ViewStyle:
        try:
            return render.ViewStyle.from_dict(json.loads(QSettings().value("view_style", "{}")))
        except (TypeError, ValueError):
            return render.ViewStyle()

    def _apply_view_style(self, style: render.ViewStyle) -> None:
        self.view_style = style
        self._update_canvas()

    def display_settings(self):
        dlg = DisplaySettingsDialog(self.view_style, self)
        dlg.styleChanged.connect(self._apply_view_style)
        if dlg.exec():
            self._apply_view_style(dlg.view_style())
            QSettings().setValue("view_style", json.dumps(self.view_style.to_dict()))

    # ------------------------------------------------------------ vector drawing
    def drawing(self):
        """The drawing for the current state and settings, or None if not built yet."""
        s = self.state
        if self._drawing is None or not self._has_labels():
            return None
        key, labels, d = self._drawing
        if labels is s.labels and key == _drawing_key(s, self.settings):
            return d
        return None

    def _request_drawing(self):
        if self._has_labels():
            self._drawing_timer.start()

    def _build_drawing(self):
        if self._drawing_task is not None or not self._has_labels():
            return  # rebuilt when the running task finishes
        s, settings = self.state, self.settings
        key = _drawing_key(s, settings)
        task = workers.Task(pipeline.build, s, settings)
        self._drawing_task = task
        self.statusBar().showMessage("Building lines and numbers…")

        def done(d):
            self._drawing_task = None
            self._drawing = (key, s.labels, d)
            self.statusBar().clearMessage()
            if self.drawing() is None:
                self._request_drawing()  # the state or settings changed meanwhile
                return
            pl = placement(d, self.settings)
            msg = (f"{len(d.numbers)} regions, {len(d.lines)} lines")
            if d.misfits:
                msg += f" — {d.misfits} numbers don't fit their region (red)"
            if not pl.fits:
                msg += " — figure does not fit the sheet"
            self.statusBar().showMessage(msg, 8000)
            if self.view.currentData() in ("numbers", "painted"):
                self._update_canvas()

        def fail(err):
            self._drawing_task = None
            self.statusBar().clearMessage()
            QMessageBox.warning(self, APP, err)

        task.signals.done.connect(done)
        task.signals.failed.connect(fail)
        workers.start(task)

    # ------------------------------------------------------------ background work
    def _run(self, message: str, fn, on_done, *args, **kwargs):
        task = workers.Task(fn, *args, **kwargs)
        self._tasks.add(task)
        self._set_busy(+1, message)

        def finish(result):
            self._tasks.discard(task)
            self._set_busy(-1)
            on_done(result)

        def fail(err):
            self._tasks.discard(task)
            self._set_busy(-1)
            QMessageBox.warning(self, APP, err)

        task.signals.done.connect(finish)
        task.signals.failed.connect(fail)
        workers.start(task)

    def _set_busy(self, delta: int, message: str = ""):
        self._busy += delta
        busy = self._busy > 0
        for w in (self.mask_panel, self.quantize_panel, self.cleanup_panel, self.palette_panel):
            w.setEnabled(not busy)
        if busy:
            self.statusBar().showMessage(message + "…")
            self.setCursor(Qt.CursorShape.BusyCursor)
        else:
            self.statusBar().clearMessage()
            self.unsetCursor()

    def _labels_changed(self, description: str, fn, *args):
        """Run a label-map operation in the background."""
        base = self.state

        def work():
            labels, palette = fn(*args)
            return base.evolve(labels=labels, palette=tuple(palette), description=description)

        self._run(description, work, self._commit)

    # ------------------------------------------------------------ file actions
    def open_image(self):
        last = QSettings().value("last_dir", os.path.expanduser("~"))
        path, _ = QFileDialog.getOpenFileName(self, "Open image", last, IMAGE_FILTER)
        if path:
            self.load_image(path)

    def load_image(self, path: str):
        QSettings().setValue("last_dir", os.path.dirname(path))
        tol = self.mask_panel.auto_tol.value()

        def work():
            img = quantize.load_image(path, self.settings.max_working_px)
            m = masks.keep_largest(masks.auto_background(img, tol))
            return img, m

        def done(result):
            img, m = result
            self.source_path, self.project_path = path, None
            self.history.reset(DocumentState(source=img, mask=np.ones(img.shape[:2], dtype=bool),
                                             description="Open image"))
            self.history.push(DocumentState(source=img, mask=m, description="Remove background"))
            self._drawing = None
            self.view.setCurrentIndex(0)
            self._refresh()
            self.canvas.fit()
            if self.quantize_panel.apply.isEnabled():
                self.quantize_panel._emit()  # start from a default color reduction

        self._run("Loading image", work, done)

    def open_project(self):
        last = QSettings().value("last_dir", os.path.expanduser("~"))
        path, _ = QFileDialog.getOpenFileName(self, "Open project", last, PROJECT_FILTER)
        if path:
            self.load_project_file(path)

    def load_project_file(self, path: str):
        try:
            _, state, settings = load_project(path)
        except Exception as e:
            QMessageBox.warning(self, APP, f"Could not open project:\n{e}")
            return
        self.settings, self.project_path, self.source_path = settings, path, None
        self.history.reset(state)
        self._drawing = None
        self.size_panel.set_settings(settings)
        self.view.setCurrentIndex(2 if state.labels is not None else 0)
        self._refresh()
        self.canvas.fit()

    def save_project(self, ask: bool = False):
        if self.source is None or self.state is None:
            return
        path = self.project_path
        if ask or not path:
            base = os.path.splitext(self.source_path or "untitled")[0] + ".pbn"
            path, _ = QFileDialog.getSaveFileName(self, "Save project", base, PROJECT_FILTER)
            if not path:
                return
            if not path.endswith(".pbn"):
                path += ".pbn"
        save_project(path, self.source, self.state, self.settings)
        self.project_path = path
        self.statusBar().showMessage(f"Saved {path}", 4000)
        self._refresh()

    def export(self):
        if not self._has_labels():
            return
        src = self.project_path or self.source_path or os.path.expanduser("~/paint_by_numbers")
        stem = os.path.splitext(os.path.basename(src))[0]
        base = QSettings().value("export_dir", "") or os.path.join(os.path.dirname(src),
                                                                    stem + "_laser")
        dlg = ExportDialog(base, stem, self)
        if not dlg.exec():
            return
        out_dir, name, options = dlg.dir.text(), dlg.name.text() or stem, dlg.options()
        QSettings().setValue("export_dir", out_dir)

        def done(files):
            QMessageBox.information(self, "Export finished",
                                    f"Wrote {len(files)} files to\n{out_dir}")

        self._run("Exporting", export, done, self.state, self.settings, out_dir, name, options,
                  self.drawing())

    def save_color_key(self):
        """Save the A4 color key PDF on its own, to print."""
        if not self._has_labels():
            return
        src = self.project_path or self.source_path or os.path.expanduser("~/paint_by_numbers")
        stem = os.path.splitext(os.path.basename(src))[0]
        base = os.path.join(QSettings().value("export_dir", "") or os.path.dirname(src),
                            stem + "_colors.pdf")
        path, _ = QFileDialog.getSaveFileName(self, "Save color key", base, "PDF (*.pdf)")
        if not path:
            return
        if not path.lower().endswith(".pdf"):
            path += ".pdf"
        s, settings, d0 = self.state, self.settings, self.drawing()

        def work():
            d = d0 or pipeline.build(s, settings)
            write_color_key(path, s, d, settings, stem)
            return path

        self._run("Writing color key", work,
                  lambda p: self.statusBar().showMessage(f"Saved {p}", 6000))

    def _resample(self, factor: float, method: str):
        s = self.state
        if s is None or s.source is None:
            return
        if s.vector is not None:
            QMessageBox.information(self, APP, "The figure is vectorized. Undo Vectorize to "
                                               "resample the pixels.")
            return
        h, w = resample.new_shape(s.source.shape, factor)
        if h * w > 60e6:
            QMessageBox.warning(self, APP, f"{w} × {h} px is too big.")
            return
        self._run("Resampling", resample.resample_state, self._commit, s, factor, method)

    def _settings_changed(self, settings: Settings):
        self.settings = settings
        self.cleanup_panel.set_scale(self.mm_per_px())
        self.mask_panel.set_scale(self.mm_per_px())
        self._update_canvas()

    # ------------------------------------------------------------ history
    def undo(self):
        self.history.undo()
        self._refresh()

    def redo(self):
        self.history.redo()
        self._refresh()

    def _history_jump(self, row: int):
        if row >= 0 and row != self.history.index:
            self.history.jump(row)
            self._refresh()

    # ------------------------------------------------------------ mask
    def _set_mask(self, description: str, fn):
        """Apply fn(old_mask) -> new mask in the background and commit it."""
        s, src = self.state, self.source
        if s is None or src is None:
            return

        def work():
            new = np.asarray(fn(np.asarray(s.mask)), dtype=bool)
            if not new.any():
                raise ValueError("That would remove the whole figure")
            return masks.apply_mask(s, src, new, description)

        self._run(description, work, self._commit)

    def _auto_mask(self, tol: int):
        src = self.source
        if src is not None:
            self._set_mask("Remove background",
                           lambda m: masks.keep_largest(masks.auto_background(src, tol)))

    def _tool_changed(self, tool: str):
        """A mask tool was chosen; it replaces any paint tool."""
        kind = tool.split("_")[0]
        if kind != "pan":
            self.cleanup_panel.set_paint_tool("off")
            self.vector_panel.set_tool("off")
        self.canvas.drag_enabled = False
        self.canvas.set_tool({"pan": PAN, "brush": BRUSH, "wand": CLICK}[kind])
        self._update_brush()
        if self.quantize_panel.pick.isChecked() and kind != "pan":
            self.quantize_panel.pick.setChecked(False)

    def _paint_tool_changed(self, tool: str):
        """A paint tool (Clean up tab) was chosen; it replaces any mask tool."""
        if tool == "off":
            self.canvas.set_tool(PAN)
            self.canvas.drag_enabled = False
            return
        self.mask_panel.tools.button(0).setChecked(True)  # mask tool: pan, without its signal
        if self.quantize_panel.pick.isChecked():
            self.quantize_panel.pick.setChecked(False)
        self.canvas.set_tool(CLICK if tool == "fill" else BRUSH)
        self.canvas.drag_enabled = tool == "fill"
        if self._has_labels() and self.view.currentData() == "original":
            self.view.setCurrentIndex(1)  # paint on the reduced colors
        self._update_brush()

    def _paint_active(self) -> bool:
        return self.cleanup_panel.paint_tool() != "off"

    def _vector_tool(self) -> str:
        s = self.state
        return self.vector_panel.tool() if s is not None and s.vector is not None else "off"

    def _brush_spin(self):
        if self._vector_tool() in ("brush", "fix", "erase"):
            return self.vector_panel.brush
        return self.cleanup_panel.paint_brush if self._paint_active() else self.mask_panel.brush

    def _scale_brush(self, f: float):
        spin = self._brush_spin()
        if spin is self.vector_panel.brush:  # mm, decimals
            spin.setValue(spin.value() * f)
        elif f > 1:
            spin.setValue(int(math.ceil(spin.value() * f)))
        else:
            spin.setValue(max(1, int(spin.value() * f)))

    def _brush_changed(self, r: int):
        self._update_brush()

    def _update_brush(self):
        """Brush ring size and stroke color for the active tool."""
        from PySide6.QtGui import QColor

        vtool = self._vector_tool()
        if vtool in ("brush", "fix", "erase"):
            mm = self.mm_per_px() or 1.0
            self.canvas.brush_radius = self.vector_panel.brush.value() / mm
            s, idx = self.state, self.vector_panel.fill_index()
            if vtool == "brush" and idx is not None and idx < len(s.palette):
                self.canvas.brush_color = QColor(*s.palette[idx], 200)
            elif vtool == "erase":
                self.canvas.brush_color = QColor(255, 60, 60, 140)
            else:
                self.canvas.brush_color = QColor(255, 255, 255, 140)
            return
        self.canvas.brush_radius = self._brush_spin().value()
        if self._paint_active():
            tool, s = self.cleanup_panel.paint_tool(), self.state
            idx = self.cleanup_panel.paint_index()
            if tool == "brush" and s is not None and idx is not None and idx < len(s.palette):
                self.canvas.brush_color = QColor(*s.palette[idx], 200)
            else:
                self.canvas.brush_color = QColor(255, 255, 255, 140)
            return
        include = self.mask_panel.tool() == "brush_include"
        self.canvas.brush_color = QColor(80, 255, 120, 140) if include else QColor(255, 60, 60, 140)

    def _paint_labels(self, description: str, fn):
        """Apply a hand edit fn(labels) -> labels now (strokes are quick, and in order)."""
        s = self.state
        if not self._has_labels():
            return
        try:
            labels = fn(np.asarray(s.labels))
        except ValueError as err:
            self.statusBar().showMessage(str(err), 5000)
            return
        if labels is s.labels or np.array_equal(labels, s.labels):
            return
        labels, palette = quantize.compact_masked(labels, s.palette)
        self._commit(s.evolve(labels=labels, palette=tuple(palette), description=description))

    def _stroke(self, points: list):
        if self.source is None or not points:
            return
        if self._vector_tool() in ("brush", "fix", "erase"):
            self._vector_stroke(points)
            return
        if self._paint_active():
            area = masks.brush(self.source.shape, points, self.cleanup_panel.paint_brush.value())
            if self.cleanup_panel.paint_tool() == "fix":
                self._paint_labels("Fix brush", lambda L: paint.fix(L, area))
            else:
                c = self.cleanup_panel.paint_index()
                if c is not None:
                    self._paint_labels(f"Brush {c + 1}", lambda L: paint.paint(L, area, c))
            return
        include = self.mask_panel.tool() == "brush_include"
        shape, r = self.source.shape, self.mask_panel.brush.value()
        if include:
            self._set_mask("Paint in", lambda m: m | masks.brush(shape, points, r))
        else:
            self._set_mask("Paint out", lambda m: m & ~masks.brush(shape, points, r))

    def _wand(self, y: int, x: int, include: bool):
        src = self.source
        tol, cont = self.mask_panel.wand_tol.value(), self.mask_panel.contiguous.isChecked()
        if include:
            self._set_mask("Wand: add", lambda m: m | masks.wand(src, y, x, tol, cont))
        else:
            self._set_mask("Wand: remove", lambda m: m & ~masks.wand(src, y, x, tol, cont))

    def _mask_op(self, op: str, px: int):
        radius = max(1, round(px / 2))
        if op == "keep_largest":
            self._set_mask("Keep largest piece", masks.keep_largest)
        elif op == "fill_holes":
            area = max(2, math.ceil(math.pi / 4 * px * px))
            self._set_mask(f"Fill holes < {px} px", lambda m: masks.fill_holes(m, area))
        elif op == "open":
            self._set_mask(f"Remove thin parts < {px} px", lambda m: masks.open_mask(m, radius))
        elif op == "close":
            self._set_mask(f"Fill notches < {px} px", lambda m: masks.close_mask(m, radius))

    # ------------------------------------------------------------ colors
    def _quantize(self, params: dict):
        s = self.state
        if self.source is None or s is None:
            return
        names = {"kmeans": "K-means", "fixed": "Fixed palette",
                 "median_cut": "Median cut", "octree": "Octree"}
        desc = names[params["method"]]
        if params["method"] != "fixed":
            desc += f", {params['k']} colors"
        src, m = self.source, np.asarray(s.mask)
        self._labels_changed(desc, lambda: quantize.quantize_masked(src, m, **params))
        if self.view.currentData() == "original":
            self.view.setCurrentIndex(1)

    def _cleanup(self, tool: str, px: int, target):
        s = self.state
        if not self._has_labels():
            return
        labels, palette = np.asarray(s.labels), s.palette
        radius = max(1, round(px / 2))
        what = f" ({target + 1}: {hex_color(palette[target])})" if target is not None else ""
        M = cleanup.masked
        if tool == "unnumbered":
            mm, size = self.mm_per_px(), self.settings.min_font_mm
            fn = lambda: (remove_unnumberable(labels, mm, size, target), palette)
            desc = f"Remove patches too small for a {size:g} mm number"
        elif tool == "remove_small":
            area = max(2, math.ceil(math.pi / 4 * px * px))
            fn = lambda: (M(cleanup.remove_small_regions, labels, area, target), palette)
            desc = f"Remove patches < {px} px"
        elif tool == "open":
            fn = lambda: (M(cleanup.open_labels, labels, radius, target), palette)
            desc = f"Shrink & grow {px} px"
        elif tool == "close":
            fn = lambda: (M(cleanup.close_labels, labels, radius, target), palette)
            desc = f"Grow & shrink {px} px"
        elif tool in ("open_each", "close_each"):
            mode = tool.split("_")[0]
            fn = lambda: (M(cleanup.morph_each_region, labels, radius, mode, target), palette)
            desc = (f"Deflate & inflate each patch {px} px" if mode == "open"
                    else f"Inflate & deflate each patch {px} px")
        else:
            fn = lambda: (M(cleanup.majority_filter, labels, radius, target), palette)
            desc = f"Smooth {px} px"
        self._labels_changed(desc + what, lambda: quantize.compact_masked(*fn()))

    def _recolor_palette(self, index: int, color):
        s = self.state
        palette = list(s.palette)
        palette[index] = tuple(color)
        self._commit(s.evolve(palette=tuple(palette), description=f"Recolor {hex_color(color)}"))

    def _merge_palette(self, keep: int, merge: list):
        s = self.state
        if s.vector is not None:
            vm = s.vector
            faces = [(p, keep if c in merge else c) for p, c in vm.faces]
            self._run(f"Merge {len(merge) + 1} colors",
                      lambda: pipeline.with_vector(s, vec.rebuild(faces, vm.shape, base=vm),
                                                   f"Merge {len(merge) + 1} colors"),
                      self._commit)
            return
        labels = np.asarray(s.labels)
        self._labels_changed(f"Merge {len(merge) + 1} colors",
                             cleanup.merge_colors, labels, s.palette, keep, merge)

    # ------------------------------------------------------------ vector stage
    def _vectorize(self):
        s, settings = self.state, self.settings
        if not self._has_labels() or s.vector is not None:
            return

        def done(state):
            self._commit(state)
            self.left_tabs.setCurrentIndex(3)  # the pixel tabs are locked now
            if self.view.currentData() == "original":
                self.view.setCurrentIndex(1)

        self._run("Vectorizing", pipeline.vectorize, done, s, settings)

    def _vector_op(self, op: str, value: float, target):
        s = self.state
        if s is None or s.vector is None:
            return
        vm, mm = s.vector, self.mm_per_px()
        px = value / mm  # sizes in the panel are mm
        what = f" ({target + 1})" if target is not None else ""
        if op == "remove_small":
            fn, desc = (lambda: vec.remove_small(vm, value / mm ** 2, target),
                        f"Remove patches < {value:g} mm²{what}")
        elif op == "unnumbered":
            size = self.settings.min_font_mm
            fn, desc = (lambda: vec.remove_unnumberable(vm, mm, size, target),
                        f"Remove patches too small for a {size:g} mm number{what}")
        elif op in ("grow", "shrink", "open", "close"):
            f = {"grow": vec.grow_color, "shrink": vec.shrink_color, "open": vec.open_color,
                 "close": vec.close_color}[op]
            name = {"grow": "Grow", "shrink": "Shrink", "open": "Remove thin parts of",
                    "close": "Fill notches of"}[op]
            fn, desc = lambda: f(vm, target, px), f"{name} color {target + 1} by {value:g} mm"
        elif op == "outline":
            fn, desc = (lambda: vec.offset_outline(vm, px),
                        f"{'Grow' if value > 0 else 'Shrink'} outline {abs(value):g} mm")
        elif op == "smooth":
            fn, desc = lambda: vec.smooth_borders(vm, value, target), f"Smooth borders{what}"
        else:
            return
        self._run(desc, lambda: pipeline.with_vector(s, fn(), desc), self._commit)

    def _face_edit(self, description: str, fn):
        s = self.state
        try:
            vm = fn(s.vector)
        except ValueError as err:
            QMessageBox.warning(self, APP, str(err))
            return
        if vm is s.vector:
            return  # nothing changed (e.g. a stroke outside the figure)
        self._commit(pipeline.with_vector(s, vm, description))

    def _vector_menu(self, y: int, x: int, pos):
        s = self.state
        i = s.vector.face_at(x + 0.5, y + 0.5)
        if i is None:
            return
        c = s.vector.faces[i][1]
        menu = QMenu(self)
        area = s.vector.faces[i][0].area * self.mm_per_px() ** 2
        menu.addAction(f"Color {c + 1}: {hex_color(s.palette[c])}   ({area:.0f} mm²)").setEnabled(False)
        sub = menu.addMenu("Paint this patch as")
        from .widgets import color_icon
        for k, col in enumerate(s.palette):
            if k != c:
                sub.addAction(color_icon(col), f"{k + 1}: {hex_color(col)}").triggered.connect(
                    lambda _=False, k=k: self._face_edit(f"Paint patch as {k + 1}",
                                                         lambda vm: vec.recolor_face(vm, i, k)))
        menu.addAction("Merge into its neighbor").triggered.connect(
            lambda: self._face_edit("Merge patch", lambda vm: vec.merge_face(vm, i)))
        menu.addAction("Remove from the figure").triggered.connect(
            lambda: self._face_edit("Remove patch", lambda vm: vec.delete_face(vm, i)))
        menu.addSeparator()
        menu.addAction("Recolor this palette color…").triggered.connect(
            lambda: self.palette_panel.recolor(c))
        menu.addAction("Use color in the Vector tab").triggered.connect(
            lambda: self.vector_panel.select_color(c))
        menu.exec(pos)

    def _vector_tool_changed(self, tool: str):
        on = tool != "off"
        if on:
            self.mask_panel.tools.button(0).setChecked(True)
            if self.quantize_panel.pick.isChecked():
                self.quantize_panel.pick.setChecked(False)
            if self.view.currentData() == "original":
                self.view.setCurrentIndex(1)
        self.canvas.set_tool({"off": PAN, "fill": CLICK}.get(tool, BRUSH))
        self.canvas.drag_enabled = tool == "fill"
        self._update_brush()

    def _vector_stroke(self, points: list):
        """A stroke of the vector brush, fix brush or eraser; one undo step."""
        s, tool = self.state, self._vector_tool()
        r = self.vector_panel.brush.value() / self.mm_per_px()
        area = vec.stroke_area([(x, y) for y, x in points], r)
        if tool == "brush":
            c = self.vector_panel.fill_index()
            if c is None:
                return
            grow = self.vector_panel.grow_figure.isChecked()
            self._face_edit(f"Brush {c + 1}", lambda vm: vec.paint_area(vm, area, c, grow))
        elif tool == "fix":
            self._face_edit("Fix brush", lambda vm: vec.fix_area(vm, area))
        elif tool == "erase":
            self._face_edit("Eraser", lambda vm: vec.erase_area(vm, area))

    def _color_at(self, y: int, x: int):
        """The palette color under (y, x) as a QColor, or None outside the figure."""
        from PySide6.QtGui import QColor

        s = self.state
        if not self._has_labels():
            return None
        c = int(s.labels[y, x])
        return None if c == EXCLUDED else QColor(*s.palette[c])

    def _pick_fill_color(self, c: int):
        """Ctrl+click: the color under the mouse becomes the fill color."""
        self.cleanup_panel.set_paint_index(c)
        self.vector_panel.set_fill_index(c)
        self.statusBar().showMessage(
            f"Fill color: {c + 1} {hex_color(self.state.palette[c])}. Click patches to fill "
            f"them, or drag from one patch onto another.", 6000)

    def _canvas_drag(self, y0: int, x0: int, y1: int, x1: int):
        """Drag from a patch onto another with a fill tool: the second takes the first's color."""
        s = self.state
        if not self._has_labels():
            return
        if s.vector is not None and self._vector_tool() == "fill":
            vm = s.vector
            src, dst = vm.face_at(x0 + 0.5, y0 + 0.5), vm.face_at(x1 + 0.5, y1 + 0.5)
            if src is None or dst is None or vm.faces[src][1] == vm.faces[dst][1]:
                return
            c = vm.faces[src][1]
            self._face_edit(f"Paint patch as {c + 1}", lambda v: vec.recolor_face(v, dst, c))
        elif s.vector is None and self.cleanup_panel.paint_tool() == "fill":
            c, d = int(s.labels[y0, x0]), int(s.labels[y1, x1])
            if c == EXCLUDED or d == EXCLUDED or c == d:
                return
            self._repaint_region(y1, x1, c)

    def _palette_selected(self, index: int):
        # Highlights and sets the paint color. The cleanup target is chosen in the Clean up
        # tab (or with the canvas menu), so a click to look at a patch does not limit the
        # next cleanup.
        self._highlight = index
        self.cleanup_panel.set_paint_index(index)
        self.vector_panel.set_fill_index(index)
        self._update_canvas()

    def _clear_highlight(self):
        if self._highlight is not None:
            self._highlight = None
            self.palette_panel.list.clearSelection()
            self._update_canvas()

    def _repaint_region(self, y: int, x: int, color: int | None):
        """Give the patch under (y, x) another color, or exclude it (color None)."""
        s = self.state
        if color is None:
            mask = np.asarray(s.mask) & ~paint.patch_at(s.labels, y, x)
            self._commit(masks.apply_mask(s, self.source, mask, "Exclude patch"))
            return
        self._paint_labels(f"Paint patch as {color + 1}",
                           lambda L: paint.fill_patch(L, y, x, color))

    # ------------------------------------------------------------ canvas interaction
    def _pick_toggled(self, on: bool):
        if on:
            self.mask_panel.tools.button(0).click()  # pan tool; clicks pick colors
            self.canvas.set_tool(CLICK)
            self.view.setCurrentIndex(0)
            self.statusBar().showMessage("Click the image to add colors to the palette list")
        else:
            self.canvas.set_tool(PAN)
            self.statusBar().clearMessage()

    def _canvas_click(self, y: int, x: int, mod: bool = False):
        if self.source is None:
            return
        if self.quantize_panel.pick.isChecked():
            self.quantize_panel.add_color(tuple(int(c) for c in self.source[y, x]))
            return
        s = self.state
        if s is not None and s.vector is not None and self._vector_tool() != "off":
            c = int(s.labels[y, x])
            if c == EXCLUDED:
                return
            if mod:
                self._pick_fill_color(c)
                return
            if self._vector_tool() != "fill":
                return  # brushes paint by strokes
            i, k = s.vector.face_at(x + 0.5, y + 0.5), self.vector_panel.fill_index()
            if i is not None and k is not None and s.vector.faces[i][1] != k:
                self._face_edit(f"Paint patch as {k + 1}", lambda v: vec.recolor_face(v, i, k))
            return
        if self._paint_active() and self._has_labels():
            c = int(self.state.labels[y, x])
            if mod:  # Ctrl+click: pick the color under the mouse
                if c != EXCLUDED:
                    self._pick_fill_color(c)
                return
            if self.cleanup_panel.paint_tool() == "fill":
                idx = self.cleanup_panel.paint_index()
                if idx is not None and c != EXCLUDED and c != idx:
                    self._repaint_region(y, x, idx)
            return
        tool = self.mask_panel.tool()
        if tool.startswith("wand"):
            self._wand(y, x, (tool == "wand_include") != mod)
            return
        if self._has_labels() and self.view.currentData() != "original":
            c = int(self.state.labels[y, x])
            if c == EXCLUDED:
                self._clear_highlight()
            else:
                self.palette_panel.list.setCurrentRow(c)  # highlights via the palette panel

    def _canvas_menu(self, y: int, x: int, pos):
        if not self._has_labels():
            return
        s = self.state
        if s.vector is not None:
            self._vector_menu(y, x, pos)
            return
        c = int(s.labels[y, x])
        if c == EXCLUDED:
            return
        menu = QMenu(self)
        menu.addAction(f"Color {c + 1}: {hex_color(s.palette[c])}").setEnabled(False)
        sub = menu.addMenu("Paint this patch as")
        from .widgets import color_icon
        for i, col in enumerate(s.palette):
            if i != c:
                sub.addAction(color_icon(col), f"{i + 1}: {hex_color(col)}").triggered.connect(
                    lambda _=False, i=i: self._repaint_region(y, x, i))
        menu.addAction("Exclude this patch from the figure").triggered.connect(
            lambda: self._repaint_region(y, x, None))
        menu.addSeparator()
        menu.addAction("Recolor this palette color…").triggered.connect(
            lambda: self.palette_panel.recolor(c))
        menu.addAction("Use color as cleanup target").triggered.connect(
            lambda: self.cleanup_panel.select_target(c))
        menu.exec(pos)

    def _hover(self, y: int, x: int):
        if y < 0 or self.source is None:
            self.status.setText("")
            return
        mm = self.mm_per_px()
        txt = f"x {x}, y {y} px   ({x * mm:.1f}, {y * mm:.1f} mm)"
        s = self.state
        if s is not None and s.mask is not None and not s.mask[y, x]:
            txt += "   ·   excluded"
        elif self._has_labels() and s.labels[y, x] != EXCLUDED:
            c = int(s.labels[y, x])
            txt += f"   ·   color {c + 1} {hex_color(s.palette[c])}"
        self.status.setText(txt)
