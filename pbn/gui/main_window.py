"""Main application window: the steps, the canvas and its tools, history and worker tasks."""
from __future__ import annotations

import json
import math
import os
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QColor, QKeySequence
from PySide6.QtWidgets import (QComboBox, QDockWidget, QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QListWidget, QMainWindow, QMenu, QMessageBox, QProgressBar,
                               QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QTabBar,
                               QTabWidget, QToolBar, QToolButton, QVBoxLayout,
                               QWidget)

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
from .canvas import ImageCanvas
from .cleanup_panel import CleanupPanel
from .dialogs import DisplaySettingsDialog, ExportDialog
from .mask_panel import MaskPanel
from .palette_panel import PalettePanel
from .quantize_panel import QuantizePanel
from .size_panel import SizePanel
from .steps import ALWAYS, ALWAYS_RIGHT, BRUSH_KEYS, STEP_KEYS, STEPS, TOOLS, step
from .vector_panel import VectorPanel
from .widgets import hint

VIEWS = [
    ("original", "Original + mask"),
    ("quantized", "Colors"),
    ("numbers", "Lines and numbers"),
    ("painted", "Painted preview"),
    ("sheet", "On the sheet"),  # only in the Size step
]
VIEW_KEYS = [k for k, _ in VIEWS]
MAX_PREVIEW_PX = 4000  # longest side of the vector previews


def preview_scale(shape) -> float:
    """Preview pixels per working pixel for the vector views."""
    return min(2.0, MAX_PREVIEW_PX / max(shape[:2]))


IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.gif *.tif *.tiff *.webp)"
PROJECT_EXT = ".patchwork"
PROJECT_FILTER = "Patchwork project (*.patchwork *.pbn)"
APP = "Patchwork"
BRUSH_TOOLS = ("mask_brush", "brush", "fix", "erase")
TOOL_STYLE = ("QToolButton { border: 1px solid palette(mid); border-radius: 4px; "
              "padding: 3px 10px; margin: 2px; } "
              "QToolButton:checked { background: palette(highlight); "
              "color: palette(highlighted-text); } "
              "QToolButton:disabled { color: palette(placeholder-text); }")


def is_project(path: str) -> bool:
    return path.lower().endswith((PROJECT_EXT, ".pbn"))


def _drawing_key(state: DocumentState, s: Settings):
    return (id(state.labels), id(state.vector), s.width_mm, s.simplify_mm, s.smooth, s.smooth_px,
            s.min_font_mm, s.max_font_mm)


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
        self.tool = "pan"
        self._sheet_view = None       # render.SheetView while the sheet is shown, else None
        # mm per px, kept while working in the steps after Size: a hand edit that changes the
        # piece's extent then changes its size in mm instead of rescaling it.
        self._locked_scale: float | None = None
        # Vector drawing of the current state, built in the background.
        self._drawing = None          # (key, labels, Drawing)
        self._figure = None           # (figure mask array, box, hull), cached per array
        self._drawing_task = None
        self._drawing_timer = QTimer(self)
        self._drawing_timer.setSingleShot(True)
        self._drawing_timer.setInterval(250)
        self._drawing_timer.timeout.connect(self._build_drawing)

        self.canvas = ImageCanvas()
        self.canvas.clicked.connect(self._canvas_click)
        self.canvas.contextRequested.connect(self._canvas_menu)
        self.canvas.hovered.connect(self._hover)
        self.canvas.stroked.connect(self._stroke)
        self.canvas.dragged.connect(self._canvas_drag)
        self.canvas.drag_color = self._color_at

        self.mask_panel = MaskPanel()
        self.quantize_panel = QuantizePanel()
        self.cleanup_panel = CleanupPanel()
        self.vector_panel = VectorPanel()
        self.size_panel = SizePanel(self.settings, self)
        self.palette_panel = PalettePanel()
        self.history_list = QListWidget()
        self.history_list.currentRowChanged.connect(self._history_jump)

        self._build_center()
        self._build_step_dock()
        for box, keys in ((self.mask_panel.tool_box, ("mask_brush", "wand")),
                          (self.cleanup_panel.tool_box, ("fill", "brush", "fix")),
                          (self.vector_panel.tool_box, ("fill", "brush", "fix", "erase"))):
            box.setStyleSheet(TOOL_STYLE)
            for key in keys:  # the same actions as the tool bar, so they stay in step
                b = QToolButton()
                b.setDefaultAction(self.tool_actions[key])
                box.layout().addWidget(b)
            box.layout().addStretch()
        right = QTabWidget()
        right.addTab(self.palette_panel, "Palette")
        right.addTab(self.history_list, "History")
        self._dock("Palette", right, Qt.DockWidgetArea.RightDockWidgetArea)

        self.mask_panel.autoRequested.connect(self._auto_mask)
        self.mask_panel.brushChanged.connect(self._update_brush)
        self.mask_panel.opRequested.connect(self._mask_op)
        self.mask_panel.resetRequested.connect(
            lambda: self._set_mask("Use the whole image", lambda m: np.ones_like(m)))
        self.mask_panel.invertRequested.connect(lambda: self._set_mask("Invert mask", lambda m: ~m))
        self.quantize_panel.applyRequested.connect(self._quantize)
        self.quantize_panel.pickToggled.connect(
            lambda on: self._set_tool("pick" if on else "pan"))
        self.cleanup_panel.opRequested.connect(self._cleanup)
        self.cleanup_panel.paintBrushChanged.connect(self._update_brush)
        self.cleanup_panel.paintColorChanged.connect(self._update_brush)
        self.vector_panel.vectorizeRequested.connect(self._vectorize)
        self.vector_panel.opRequested.connect(self._vector_op)
        self.vector_panel.brushChanged.connect(self._update_brush)
        self.palette_panel.recolorRequested.connect(self._recolor_palette)
        self.palette_panel.mergeRequested.connect(self._merge_palette)
        self.palette_panel.selected.connect(self._palette_selected)
        self.size_panel.settingsChanged.connect(self._settings_changed)
        self.size_panel.refitRequested.connect(self._refit)
        self.size_panel.exportRequested.connect(self.export)
        self.size_panel.colorKeyRequested.connect(self.save_color_key)
        self.size_panel.resampleRequested.connect(self._resample)

        self._build_actions()
        self._build_status_bar()
        self.step_bar.setCurrentIndex(0)
        self._step_changed(0)
        self._refresh()

    # ------------------------------------------------------------ layout
    def _build_center(self):
        """Tool bar, canvas (or the start page without an image) and the hint line."""
        self.tool_bar = QToolBar("Tools")
        self.tool_bar.setMovable(False)
        self.tool_bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.tool_group = QActionGroup(self)
        self.tool_group.setExclusive(True)
        self.tool_actions: dict[str, QAction] = {}
        for key, t in TOOLS.items():
            a = QAction(t.label, self)
            a.setCheckable(True)
            a.setShortcut(QKeySequence(t.shortcut))
            a.setToolTip(f"{t.label} ({t.shortcut})")
            a.triggered.connect(lambda _=False, k=key: self._set_tool(k))
            self.tool_group.addAction(a)
            self.tool_bar.addAction(a)
            self.tool_actions[key] = a
        self.tool_bar.setStyleSheet(TOOL_STYLE)
        self.tool_bar.addSeparator()
        self.tool_title = QLabel()
        self.tool_title.setStyleSheet("padding: 0 6px; color: palette(placeholder-text);")
        self.tool_bar.addWidget(self.tool_title)

        # Shown on the pixel steps once the figure has shapes.
        self.banner = QFrame()
        self.banner.setStyleSheet("QFrame { background: #5a4a1a; color: #ffe9a8; }")
        row = QHBoxLayout(self.banner)
        row.setContentsMargins(10, 6, 10, 6)
        self.banner_text = QLabel()
        self.banner_text.setWordWrap(True)
        row.addWidget(self.banner_text, 1)
        undo_vec = QPushButton("Undo Vectorize")
        undo_vec.clicked.connect(self._undo_vectorize)
        row.addWidget(undo_vec)
        self.banner.setVisible(False)

        start = QWidget()
        lay = QVBoxLayout(start)
        lay.addStretch()
        title = QLabel(f"<h1>{APP}</h1>")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        text = QLabel("Turn an image into a laser-cut paint-by-numbers piece.<br>"
                      "Open an image to start, or open a saved project.")
        text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(title)
        lay.addWidget(text)
        btns = QHBoxLayout()
        btns.addStretch()
        for label, slot in (("Open image…", self.open_image), ("Open project…", self.open_project)):
            b = QPushButton(label)
            b.setMinimumWidth(140)
            b.clicked.connect(slot)
            btns.addWidget(b)
        btns.addStretch()
        lay.addLayout(btns)
        lay.addStretch()
        self.center = QStackedWidget()
        self.center.addWidget(start)
        self.center.addWidget(self.canvas)

        self.hint_line = QLabel()
        self.hint_line.setStyleSheet("padding: 3px 8px; color: palette(placeholder-text);")

        central = QWidget()
        lay = QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.tool_bar)
        lay.addWidget(self.banner)
        lay.addWidget(self.center, 1)
        lay.addWidget(self.hint_line)
        self.setCentralWidget(central)

    def _build_step_dock(self):
        """One page per step in the left dock; the step bar picks the page."""
        image_body = QWidget()
        lay = QVBoxLayout(image_body)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        for label, slot in (("Open image…", self.open_image), ("Open project…", self.open_project)):
            b = QPushButton(label)
            b.clicked.connect(slot)
            row.addWidget(b)
        lay.addLayout(row)
        self.file_info = QLabel()
        self.file_info.setWordWrap(True)
        lay.addWidget(self.file_info)
        lay.addWidget(self.size_panel.resolution_page)
        bodies = {"image": image_body, "mask": self.mask_panel, "size": self.size_panel.size_page,
                  "colors": self.quantize_panel,
                  "cleanup": self.cleanup_panel, "shapes": self.vector_panel,
                  "export": self.size_panel.export_page}
        self.step_bodies = bodies
        self.step_pages = QStackedWidget()
        self.next_buttons: dict[int, QPushButton] = {}
        for i, st in enumerate(STEPS):
            page = QWidget()
            lay = QVBoxLayout(page)
            head = QLabel(f"<h3 style='margin:0'>{i + 1}. {st.title}"
                          + (" <span style='font-weight:normal'>(optional)</span>"
                             if st.optional else "") + "</h3>")
            lay.addWidget(head)
            lay.addWidget(hint(st.blurb))
            lay.addWidget(bodies[st.key])
            if i + 1 < len(STEPS):
                nxt = QPushButton(f"Next: {STEPS[i + 1].title}  →")
                nxt.clicked.connect(lambda _=False, j=i + 1: self.step_bar.setCurrentIndex(j))
                row = QHBoxLayout()
                row.addStretch()
                row.addWidget(nxt)
                lay.addLayout(row)
                self.next_buttons[i] = nxt
            lay.addStretch()
            self.step_pages.addWidget(self._scroll(page))
        self.step_dock = self._dock("Step", self.step_pages, Qt.DockWidgetArea.LeftDockWidgetArea)

    def _build_status_bar(self):
        sb = self.statusBar()
        self.busy_bar = QProgressBar()
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setMaximumWidth(90)
        self.busy_bar.setMaximumHeight(14)
        self.busy_label = QLabel()
        self.preview_label = QLabel("Updating preview…")
        self.preview_label.setStyleSheet("color: palette(placeholder-text); padding: 0 6px;")
        for w in (self.busy_bar, self.busy_label, self.preview_label):
            w.setVisible(False)
            sb.addPermanentWidget(w)
        self.status = QLabel()  # mouse position and the color under it
        sb.addPermanentWidget(self.status)
        self.stage_label = QLabel()
        self.size_label = QLabel()
        self.patch_count = QLabel()  # always visible: patches to paint
        self.patch_count.setStyleSheet("font-weight: bold;")
        for w in (self.stage_label, self.size_label, self.patch_count):
            w.setContentsMargins(8, 0, 8, 0)
            sb.addPermanentWidget(w)

    def _scroll(self, w):
        s = QScrollArea()
        s.setWidget(w)
        s.setWidgetResizable(True)
        s.setMinimumWidth(360)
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

        m = self.menuBar().addMenu("&Steps")
        for i, st in enumerate(STEPS):
            act(f"{i + 1}. {st.title}", lambda _=False, i=i: self._go_step(i), f"Ctrl+{i + 1}", m)
        m.addSeparator()
        act("Next step", lambda: self._go_step(self.step_bar.currentIndex() + 1), "Ctrl+Right", m)
        act("Previous step", lambda: self._go_step(self.step_bar.currentIndex() - 1),
            "Ctrl+Left", m)

        m = self.menuBar().addMenu("&View")
        act("Fit to window", self.canvas.fit, "F", m)
        act("Clear highlight", self._clear_highlight, "Esc", m)
        act("Display settings…", self.display_settings, None, m)
        m.addSeparator()

        tb = QToolBar("Steps")
        tb.setMovable(False)
        self.addToolBar(tb)
        tb.addAction(self.undo_action)
        tb.addAction(self.redo_action)
        tb.addSeparator()
        self.step_bar = QTabBar()
        self.step_bar.setExpanding(False)
        self.step_bar.setDrawBase(False)
        self.step_bar.setUsesScrollButtons(False)
        self.step_bar.setElideMode(Qt.TextElideMode.ElideNone)
        for i, st in enumerate(STEPS):
            self.step_bar.addTab(f"{i + 1}  {st.title}".replace("&", "&&"))
        self.step_bar.currentChanged.connect(self._step_changed)
        tb.addWidget(self.step_bar)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)
        tb.addWidget(QLabel(" View: "))
        self.view = QComboBox()
        for i, (key, label) in enumerate(VIEWS):
            self.view.addItem(label, key)
            if key == "sheet":
                self.view.view().setRowHidden(i, True)
                continue
            act(label, lambda _=False, i=i: self.view.setCurrentIndex(i), str(i + 1), m)
        self.view.currentIndexChanged.connect(lambda _: self._update_canvas())
        tb.addWidget(self.view)

    # ------------------------------------------------------------ steps
    @property
    def step_key(self) -> str:
        return STEP_KEYS[max(0, self.step_bar.currentIndex())]

    def _go_step(self, i: int) -> None:
        if 0 <= i < len(STEPS) and self.step_bar.isTabEnabled(i):
            self.step_bar.setCurrentIndex(i)

    def _step_changed(self, i: int) -> None:
        if i < 0 or not hasattr(self, "view"):
            return
        st = STEPS[i]
        self.step_pages.setCurrentIndex(i)
        self.step_dock.setWindowTitle(f"Step {i + 1} of {len(STEPS)}: {st.title}"
                                      .replace("&", "&&"))
        if i > STEP_KEYS.index("size"):
            if self._locked_scale is None:
                self._locked_scale = self.mm_per_px()
        else:
            self._locked_scale = None
        self._set_view(st.view)
        self._set_tool("pan")
        self._update_step_ui()

    def _set_view(self, key: str) -> None:
        """Show a view. "sheet" (the piece on the sheet) belongs to the Size step: the view
        menu is off while it shows, and other steps can't choose it."""
        self.view.setEnabled(key != "sheet")
        if self.view.currentData() != key:
            self.view.setCurrentIndex(VIEW_KEYS.index(key))

    def _locked(self, key: str) -> bool:
        """The step edits pixels, and the piece has shapes now."""
        return step(key).pixels and pipeline.stage(self.state) == "vector"

    def _update_step_ui(self) -> None:
        """Step bar marks, the lock banner and the tools of the current step."""
        s = self.state
        has_src = s is not None and s.source is not None
        has_labels = self._has_labels()
        has_vec = pipeline.stage(s) == "vector"
        masked = has_src and s.mask is not None and not np.asarray(s.mask).all()
        done = {"image": has_src, "mask": masked, "size": has_src, "colors": has_labels,
                "cleanup": False, "shapes": has_vec, "export": False}
        reachable = {"image": True, "mask": has_src, "size": has_src, "colors": has_src,
                     "cleanup": has_labels, "shapes": has_labels, "export": has_labels}
        grey = self.palette().color(self.palette().ColorGroup.Disabled,
                                    self.palette().ColorRole.WindowText)
        for i, st in enumerate(STEPS):
            locked = self._locked(st.key)
            self.step_bar.setTabText(i, f"{'✓ ' if done[st.key] else ''}{i + 1}  "
                                        f"{st.title}".replace("&", "&&"))
            self.step_bar.setTabEnabled(i, reachable[st.key] or i == self.step_bar.currentIndex())
            self.step_bar.setTabTextColor(i, grey if locked else QColor())
            tip = st.blurb
            if locked:
                tip += "\nLocked: the piece has shapes now. Undo Vectorize to change the pixels."
            elif not reachable[st.key]:
                tip += "\nOpen an image first." if not has_src else "\nReduce the colors first."
            self.step_bar.setTabToolTip(i, tip)
            if i in self.next_buttons:
                self.next_buttons[i].setEnabled(reachable[STEPS[i + 1].key])
        key = self.step_key
        locked = self._locked(key)
        self.step_bodies[key].setEnabled(not locked)
        self.size_panel.resample_section.setEnabled(not has_vec)
        if locked:
            self.banner_text.setText(
                f"<b>{step(key).title} is locked.</b> The colors are shapes now (Shapes step), "
                "so the pixels can't be changed. Undo Vectorize to go back to the pixels; "
                "the shape edits are then lost.")
        self.banner.setVisible(locked)
        self._update_tools()

    def _tool_available(self, key: str) -> bool:
        s = self.state
        if s is None or s.source is None or self._locked(self.step_key):
            return key == "pan"
        if self.step_key == "cleanup" and key != "pan":
            return self._has_labels()
        if self.step_key == "shapes" and key != "pan":
            return s.vector is not None
        return True

    def _update_tools(self) -> None:
        tools = step(self.step_key).tools
        for key, a in self.tool_actions.items():
            a.setVisible(key in tools)
            a.setEnabled(key in tools and self._tool_available(key))
        if not self.tool_actions[self.tool].isEnabled() and self.tool != "pan":
            self._set_tool("pan")
        else:
            self._update_hint()

    def _set_tool(self, key: str) -> None:
        """Choose the canvas tool; only tools of the current step can be chosen."""
        if key not in step(self.step_key).tools or not self._tool_available(key):
            key = "pan"
        self.tool = key
        t = TOOLS[key]
        self.tool_actions[key].setChecked(True)
        self.canvas.set_tool(t.mode)
        self.canvas.drag_enabled = key == "fill"
        self.canvas.right_button = t.right
        self.quantize_panel.pick.blockSignals(True)
        self.quantize_panel.pick.setChecked(key == "pick")
        self.quantize_panel.pick.blockSignals(False)
        if key == "pick":
            self._set_view("original")
        elif key in ("fill", "brush", "fix", "erase") and self.view.currentData() == "original":
            self._set_view("quantized")  # paint on the colors
        for panel in (self.mask_panel, self.cleanup_panel, self.vector_panel):
            panel.show_tool(key)
        self._update_brush()
        self._update_hint()

    def _paint_index(self) -> int | None:
        """The color the fill and brush of the current step paint with."""
        if self.step_key == "shapes":
            return self.vector_panel.fill_index()
        return self.cleanup_panel.paint_index()

    def _update_hint(self) -> None:
        if self.source is None:
            self.hint_line.setText("Open an image to start: File ▸ Open image (Ctrl+O)")
            self.tool_title.setText("")
            return
        t = TOOLS[self.tool]
        c, s = self._paint_index(), self.state
        color = (f"color {c + 1}" if c is not None and s is not None and c < len(s.palette)
                 else "the chosen color")
        text = t.action.format(color=color)
        if self.tool == "pan" and (not self._has_labels() or self._sheet_view is not None):
            text = "Left drag: pan"
        self.hint_line.setText(text + " · " + (ALWAYS_RIGHT if t.right else ALWAYS)
                               + (BRUSH_KEYS if self.tool in BRUSH_TOOLS else ""))
        self.tool_title.setText("" if self.tool == "pan" else f"Tool: {t.label}")

    def _undo_vectorize(self) -> None:
        """Go back in the history to the state just before Vectorize."""
        h = self.history
        i = h.index
        while i > 0 and h.states[i].vector is not None:
            i -= 1
        if h.states[i].vector is not None:
            return
        edits = h.index - i - 1
        if edits > 0 and QMessageBox.question(
                self, APP, f"Go back to before Vectorize? The {edits} shape edit(s) after it "
                           "stay in the history (Redo) until you make a new change.") \
                != QMessageBox.StandardButton.Yes:
            return
        h.jump(i)
        self._refresh()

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
        fitted = self.source is not None and self.size_panel.summary()[1]
        self.history.push(state)
        self._refresh()
        if fitted and self._locked_scale is not None and not self.size_panel.summary()[1]:
            self._warn_too_big()

    def _warn_too_big(self) -> None:
        """The last edit made the piece too big for the sheet."""
        st = self.settings
        box = QMessageBox(QMessageBox.Icon.Warning, APP,
                          f"The piece is now {self.size_panel.summary()[0]} and no longer fits "
                          f"the {st.sheet_w_mm:g} × {st.sheet_h_mm:g} mm sheet with the "
                          f"{st.margin_mm:g} mm margin.", parent=self)
        refit = box.addButton("Fit to sheet", QMessageBox.ButtonRole.AcceptRole)
        undo = box.addButton("Undo", QMessageBox.ButtonRole.RejectRole)
        box.addButton("Keep", QMessageBox.ButtonRole.ApplyRole)
        box.setDefaultButton(refit)
        box.exec()
        if box.clickedButton() is undo:
            self.undo()
        elif box.clickedButton() is refit:
            self._refit()

    def _refit(self) -> None:
        """Fit the piece to the sheet again with the Size step's settings; later edits
        keep the new scale."""
        if self.figure() is None:
            return
        self.size_panel.fit()
        if self._locked_scale is not None:
            self._locked_scale = self.mm_per_px()
        self._set_scales()

    def _keep_scale(self) -> None:
        """After the Size step, keep mm per px when the piece's extent changes."""
        f = self.figure()
        if self._locked_scale is None or f is None:
            return
        x0, _, x1, _ = f[0]
        want = self._locked_scale * (x1 - x0)
        if abs(want - self.settings.width_mm) > 1e-6:
            self.settings = replace(self.settings, width_mm=want)
            self.size_panel.set_settings(self.settings)

    def _set_scales(self) -> None:
        mm = self.mm_per_px()
        for p in (self.cleanup_panel, self.mask_panel, self.vector_panel):
            p.set_scale(mm)

    def _refresh(self):
        s = self.state
        self._keep_scale()
        has_labels = self._has_labels()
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
        self.stage_label.setText("" if s is None or s.source is None else
                                 "Shapes" if vector_stage else
                                 "Pixels" if has_labels else "Image")
        self.stage_label.setToolTip("Shapes: the colors are vectorized. Pixels: the colors are "
                                    "still a pixel map.")
        self._set_scales()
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
        self.size_panel.key_button.setEnabled(has_labels)
        f = self.figure()
        if f is None:
            self.size_panel.set_figure(None, None)
        else:
            x0, y0, x1, y1 = f[0]
            masked = s.mask is not None and not np.asarray(s.mask).all()
            self.size_panel.set_figure((y1 - y0, x1 - x0), f[1], masked)
        self._update_size_label()
        self.mask_panel.set_mask_info(
            None if s is None or s.mask is None else float(np.asarray(s.mask).mean()),
            None if self.source is None else self.size_panel.summary()[0])
        name = os.path.basename(self.project_path or self.source_path or "")
        self.setWindowTitle(f"{APP} — {name}" if name else APP)
        if self.source is not None:
            h, w = self.source.shape[:2]
            self.file_info.setText(f"<b>{name or 'Untitled'}</b><br>{w} × {h} px")
            self.size_panel.set_image_shape(
                (h, w), s.original.shape if s.original is not None else None, s.scale)
        else:
            self.file_info.setText("No image open.")
            self.size_panel.set_image_shape(None)
        self.center.setCurrentIndex(0 if self.source is None else 1)
        self._update_step_ui()
        self._update_canvas()

    def _update_size_label(self) -> None:
        if self.source is None:
            self.size_label.setText("")
            return
        text, fits = self.size_panel.summary()
        self.size_label.setText(text + ("" if fits else "  ·  doesn't fit the sheet"))
        self.size_label.setStyleSheet("" if fits else "color: #e03040;")

    def _has_labels(self) -> bool:
        s = self.state
        return s is not None and s.labels is not None and len(s.palette) > 0

    def _update_canvas(self):
        s = self.state
        mode = self.view.currentData()
        if self.source is None or s is None:
            self.canvas.set_image(None)
            return
        self._sheet_view = None
        if mode == "sheet":
            box, hull = self.figure()
            st = self.settings
            self._sheet_view = render.render_sheet(
                self.source, s.mask, hull, self.mm_per_px(), st.rotation_deg,
                st.sheet_w_mm, st.sheet_h_mm, st.margin_mm)
            self.canvas.set_image(self._sheet_view.image)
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
            self.preview_label.setVisible(True)
            self._drawing_timer.start()

    def _build_drawing(self):
        if self._drawing_task is not None or not self._has_labels():
            return  # rebuilt when the running task finishes
        s, settings = self.state, self.settings
        key = _drawing_key(s, settings)
        task = workers.Task(pipeline.build, s, settings)
        self._drawing_task = task
        self.preview_label.setVisible(True)

        def done(d):
            self._drawing_task = None
            self._drawing = (key, s.labels, d)
            self.preview_label.setVisible(False)
            if self.drawing() is None:
                self._request_drawing()  # the state or settings changed meanwhile
                return
            pl = placement(d, self.settings)
            msg = (f"{len(d.numbers)} regions, {len(d.lines)} lines")
            if d.misfits:
                msg += f" — {d.misfits} numbers don't fit their region (red)"
            if not pl.fits:
                msg += " — the piece does not fit the sheet"
            self.statusBar().showMessage(msg, 8000)
            if self.view.currentData() in ("numbers", "painted"):
                self._update_canvas()

        def fail(err):
            self._drawing_task = None
            self.preview_label.setVisible(False)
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
        self.step_pages.setEnabled(not busy)
        self.palette_panel.setEnabled(not busy)
        self.busy_bar.setVisible(busy)
        self.busy_label.setVisible(busy)
        if busy:
            if message:
                self.busy_label.setText(message + "…")
            self.setCursor(Qt.CursorShape.BusyCursor)
        else:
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
        """Open an image. The whole image is the piece until a mask is made (Mask step)."""
        QSettings().setValue("last_dir", os.path.dirname(path))

        def done(img):
            self.source_path, self.project_path = path, None
            self.history.reset(DocumentState(source=img, mask=np.ones(img.shape[:2], dtype=bool),
                                             description="Open image"))
            self._drawing = None
            self._highlight = None
            self.step_bar.setCurrentIndex(0)
            self._refresh()
            self._set_view("original")
            self.canvas.fit()
            if self.quantize_panel.apply.isEnabled():
                self.quantize_panel._emit()  # start from a default color reduction

        self._run("Loading image", quantize.load_image, done, path)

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
        self._highlight = None
        self.size_panel.set_settings(settings)
        self._refresh()
        key = ("shapes" if state.vector is not None else
               "colors" if state.labels is not None else "image")
        self.step_bar.setCurrentIndex(STEP_KEYS.index(key))
        self._step_changed(self.step_bar.currentIndex())
        self.canvas.fit()

    def save_project(self, ask: bool = False):
        if self.source is None or self.state is None:
            return
        path = self.project_path
        if ask or not path:
            base = os.path.splitext(path or self.source_path or "untitled")[0] + PROJECT_EXT
            path, _ = QFileDialog.getSaveFileName(self, "Save project", base, PROJECT_FILTER)
            if not path:
                return
            if not is_project(path):
                path += PROJECT_EXT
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
            QMessageBox.information(self, APP, "The piece is vectorized. Undo Vectorize to "
                                               "scale the image.")
            return
        if abs(factor - s.scale) < 1e-9 and (method == s.scale_method or factor == 1):
            self.statusBar().showMessage(f"The image is already scaled {factor:g}×.", 4000)
            return
        base = s.original if s.original is not None else s.source
        h, w = resample.new_shape(base.shape, factor)
        if h * w > 60e6:
            QMessageBox.warning(self, APP, f"{w} × {h} px is too big.")
            return
        self._run("Scaling", resample.resample_state, self._commit, s, factor, method)

    def _settings_changed(self, settings: Settings):
        self.settings = settings
        self._set_scales()
        self._update_size_label()
        self._update_brush()
        s = self.state
        if s is not None and s.mask is not None:
            self.mask_panel.set_mask_info(float(np.asarray(s.mask).mean()),
                                          self.size_panel.summary()[0])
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
                raise ValueError("That would remove the whole piece")
            return masks.apply_mask(s, src, new, description)

        self._run(description, work, self._commit)

    def _auto_mask(self, tol: int):
        src = self.source
        if src is not None:
            self._set_mask("Remove background",
                           lambda m: masks.keep_largest(masks.auto_background(src, tol)))

    # ------------------------------------------------------------ brushes
    def _brush_spin(self):
        """The brush size field (mm) of the current tool, or None for tools without one."""
        if self.tool == "mask_brush":
            return self.mask_panel.brush
        if self.tool in ("brush", "fix", "erase"):
            return self.vector_panel.brush if self.step_key == "shapes" else \
                self.cleanup_panel.paint_brush
        return None

    def _scale_brush(self, f: float):
        spin = self._brush_spin()
        if spin is not None:
            spin.setValue(spin.value() * f)

    def _update_brush(self):
        """Brush ring size and stroke color for the current tool."""
        spin = self._brush_spin()
        if spin is None:
            self._update_hint()
            return
        self.canvas.brush_radius = spin.px()
        s, idx = self.state, self._paint_index()
        if self.tool == "brush" and s is not None and idx is not None and idx < len(s.palette):
            self.canvas.brush_color = QColor(*s.palette[idx], 200)
        elif self.tool == "mask_brush":
            self.canvas.brush_color = QColor(80, 255, 120, 140)
            self.canvas.brush_color2 = QColor(255, 60, 60, 140)
        elif self.tool == "erase":
            self.canvas.brush_color = QColor(255, 60, 60, 140)
        else:
            self.canvas.brush_color = QColor(255, 255, 255, 140)
        self._update_hint()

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
        mask = labels != EXCLUDED  # growing or erasing moves the outline
        labels, palette = quantize.compact_masked(labels, s.palette)
        changes = dict(labels=labels, palette=tuple(palette), description=description)
        if not np.array_equal(mask, s.mask):
            changes["mask"] = mask
        self._commit(s.evolve(**changes))

    def _stroke(self, points: list, secondary: bool = False):
        if self.source is None or not points or self._sheet_view is not None:
            return
        tool, spin = self.tool, self._brush_spin()
        if spin is None:
            return
        if self.step_key == "shapes":
            self._vector_stroke(points)
            return
        shape, r = self.source.shape, spin.px()
        if tool == "mask_brush" and not secondary:
            self._set_mask("Paint in", lambda m: m | masks.brush(shape, points, r))
        elif tool == "mask_brush":
            self._set_mask("Paint out", lambda m: m & ~masks.brush(shape, points, r))
        elif tool == "fix":
            area = masks.brush(shape, points, r)
            self._paint_labels("Magic brush", lambda L: paint.fix(L, area))
        elif tool == "erase":
            area = masks.brush(shape, points, r)
            self._paint_labels("Eraser", lambda L: paint.erase(L, area))
        elif tool == "brush":
            c = self.cleanup_panel.paint_index()
            if c is not None:
                area = masks.brush(shape, points, r)
                grow = self.cleanup_panel.grow_figure.isChecked()
                self._paint_labels(f"Brush {c + 1}", lambda L: paint.paint(L, area, c, grow))

    def _wand(self, y: int, x: int, include: bool):
        src = self.source
        tol, cont = self.mask_panel.wand_tol.value(), self.mask_panel.contiguous.isChecked()
        if include:
            self._set_mask("Wand: add", lambda m: m | masks.wand(src, y, x, tol, cont))
        else:
            self._set_mask("Wand: remove", lambda m: m & ~masks.wand(src, y, x, tol, cont))

    def _mask_op(self, op: str, px: int, mm: float):
        radius = max(1, round(px / 2))
        if op == "keep_largest":
            self._set_mask("Keep largest piece", masks.keep_largest)
        elif op == "fill_holes":
            area = max(2, math.ceil(math.pi / 4 * px * px))
            self._set_mask(f"Fill holes < {mm:g} mm", lambda m: masks.fill_holes(m, area))
        elif op == "open":
            self._set_mask(f"Remove thin parts < {mm:g} mm", lambda m: masks.open_mask(m, radius))
        elif op == "close":
            self._set_mask(f"Fill notches < {mm:g} mm", lambda m: masks.close_mask(m, radius))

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
        if self.step_key == "colors":
            self._set_view("quantized")

    def _cleanup(self, tool: str, px: int, mm: float, target):
        s = self.state
        if not self._has_labels():
            return
        labels, palette = np.asarray(s.labels), s.palette
        radius = max(1, round(px / 2))
        what = f" ({target + 1}: {hex_color(palette[target])})" if target is not None else ""
        M = cleanup.masked
        if tool == "unnumbered":
            mmpx, size = self.mm_per_px(), self.settings.min_font_mm
            fn = lambda: (remove_unnumberable(labels, mmpx, size, target), palette)
            desc = f"Remove patches too small for a {size:g} mm number"
        elif tool == "remove_small":  # px is an area here (px²)
            fn = lambda: (M(cleanup.remove_small_regions, labels, max(2, px), target), palette)
            desc = f"Remove patches < {mm:g} mm²"
        elif tool == "thin":
            fn = lambda: (M(cleanup.open_labels, labels, radius, target), palette)
            desc = f"Remove thin parts < {mm:g} mm"
        elif tool == "gaps":
            fn = lambda: (M(cleanup.morph_each_region, labels, radius, "close", target), palette)
            desc = f"Fill narrow gaps < {mm:g} mm"
        elif tool == "smooth":
            fn = lambda: (M(cleanup.majority_filter, labels, radius, target), palette)
            desc = f"Smooth edges {mm:g} mm"
        else:
            return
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

    # ------------------------------------------------------------ shapes
    def _vectorize(self):
        s, settings = self.state, self.settings
        if not self._has_labels() or s.vector is not None:
            return
        self._run("Vectorizing", pipeline.vectorize, self._commit, s, settings)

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
        menu.addAction("Remove from the piece").triggered.connect(
            lambda: self._face_edit("Remove patch", lambda vm: vec.delete_face(vm, i)))
        menu.addSeparator()
        menu.addAction("Recolor this palette color…").triggered.connect(
            lambda: self.palette_panel.recolor(c))
        menu.addAction("Use this color for painting").triggered.connect(
            lambda: self._pick_fill_color(c))
        menu.addAction("Use this color to grow or shrink").triggered.connect(
            lambda: self.vector_panel.select_color(c))
        menu.exec(pos)

    def _vector_stroke(self, points: list):
        """A stroke of the vector brush, magic brush or eraser; one undo step."""
        tool = self.tool
        r = self.vector_panel.brush.px()
        area = vec.stroke_area([(x, y) for y, x in points], r)
        if tool == "brush":
            c = self.vector_panel.fill_index()
            if c is None:
                return
            grow = self.vector_panel.grow_figure.isChecked()
            self._face_edit(f"Brush {c + 1}", lambda vm: vec.paint_area(vm, area, c, grow))
        elif tool == "fix":
            self._face_edit("Magic brush", lambda vm: vec.fix_area(vm, area))
        elif tool == "erase":
            self._face_edit("Eraser", lambda vm: vec.erase_area(vm, area))

    def _color_at(self, y: int, x: int):
        """The palette color under (y, x) as a QColor, or None outside the figure."""
        s = self.state
        if not self._has_labels():
            return None
        c = int(s.labels[y, x])
        return None if c == EXCLUDED else QColor(*s.palette[c])

    def _pick_fill_color(self, c: int):
        """Ctrl+click: the color under the mouse becomes the paint color."""
        self.cleanup_panel.set_paint_index(c)
        self.vector_panel.set_fill_index(c)
        self._update_brush()
        self.statusBar().showMessage(f"Paint color: {c + 1} {hex_color(self.state.palette[c])}",
                                     4000)

    def _canvas_drag(self, y0: int, x0: int, y1: int, x1: int):
        """Drag from a patch onto another with the fill tool: the second takes the first's color."""
        s = self.state
        if not self._has_labels() or self.tool != "fill" or self._sheet_view is not None:
            return
        if self.step_key == "shapes" and s.vector is not None:
            vm = s.vector
            src, dst = vm.face_at(x0 + 0.5, y0 + 0.5), vm.face_at(x1 + 0.5, y1 + 0.5)
            if src is None or dst is None or vm.faces[src][1] == vm.faces[dst][1]:
                return
            c = vm.faces[src][1]
            self._face_edit(f"Paint patch as {c + 1}", lambda v: vec.recolor_face(v, dst, c))
        elif self.step_key == "cleanup" and s.vector is None:
            c, d = int(s.labels[y0, x0]), int(s.labels[y1, x1])
            if c == EXCLUDED or d == EXCLUDED or c == d:
                return
            self._repaint_region(y1, x1, c)

    def _palette_selected(self, index: int):
        # Highlights and sets the paint color. The cleanup target is chosen in the Clean up
        # step (or with the canvas menu), so a click to look at a patch does not limit the
        # next cleanup.
        self._highlight = index
        self.cleanup_panel.set_paint_index(index)
        self.vector_panel.set_fill_index(index)
        self._update_brush()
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
    def _canvas_click(self, y: int, x: int, mod: bool = False):
        if self.source is None or self._sheet_view is not None:
            return
        s, tool = self.state, self.tool
        if tool == "pick":
            self.quantize_panel.add_color(tuple(int(c) for c in self.source[y, x]))
            return
        if tool == "wand":  # right-click or Ctrl+click removes
            self._wand(y, x, not mod)
            return
        c = int(s.labels[y, x]) if self._has_labels() else EXCLUDED
        if tool in ("fill", "brush", "fix", "erase"):
            if c == EXCLUDED:
                return
            if mod:  # Ctrl+click: pick the color under the mouse
                self._pick_fill_color(c)
                return
            if tool != "fill":
                return  # brushes paint by strokes
            k = self._paint_index()
            if k is None or k == c:
                return
            if self.step_key == "shapes" and s.vector is not None:
                i = s.vector.face_at(x + 0.5, y + 0.5)
                if i is not None and s.vector.faces[i][1] != k:
                    self._face_edit(f"Paint patch as {k + 1}", lambda v: vec.recolor_face(v, i, k))
            elif s.vector is None:
                self._repaint_region(y, x, k)
            return
        if self._has_labels() and self.view.currentData() != "original":
            if c == EXCLUDED:
                self._clear_highlight()
            else:
                self.palette_panel.list.setCurrentRow(c)  # highlights via the palette panel

    def _canvas_menu(self, y: int, x: int, pos):
        if not self._has_labels() or self._sheet_view is not None:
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
        menu.addAction("Exclude this patch from the piece").triggered.connect(
            lambda: self._repaint_region(y, x, None))
        menu.addSeparator()
        menu.addAction("Recolor this palette color…").triggered.connect(
            lambda: self.palette_panel.recolor(c))
        menu.addAction("Use this color for painting").triggered.connect(
            lambda: self._pick_fill_color(c))
        menu.addAction("Use this color as the cleanup target").triggered.connect(
            lambda: self.cleanup_panel.select_target(c))
        menu.exec(pos)

    def _hover(self, y: int, x: int):
        if y < 0 or self.source is None:
            self.status.setText("")
            return
        sv = self._sheet_view
        if sv is not None:  # position on the sheet
            mx, my = (np.array([x + 0.5, y + 0.5]) - sv.origin) / sv.px_per_mm
            self.status.setText(f"{mx:.0f}, {my:.0f} mm on the sheet")
            return
        mm = self.mm_per_px()
        txt = f"{x * mm:.0f}, {y * mm:.0f} mm"
        s = self.state
        if s is not None and s.mask is not None and not s.mask[y, x]:
            txt += "  ·  outside the piece"
        elif self._has_labels() and s.labels[y, x] != EXCLUDED:
            c = int(s.labels[y, x])
            txt += f"  ·  color {c + 1} {hex_color(s.palette[c])}"
        self.status.setText(txt)
        self.status.setToolTip(f"x {x}, y {y} px")
