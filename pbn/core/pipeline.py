"""What the document holds at each stage, and the results built from it.

The steps of the workflow (mask, colors, cleanup and painting, vectorize,
vector edits) are functions that take a DocumentState and return a new one.
Each step reads and changes some of its data:

- source:  the working image (resampling changes it)
- mask:    which pixels are part of the figure
- labels:  the reduced colors per pixel (with `palette`)
- vector:  the figure as colored shapes (core.vector.VectorMap)

The shapes are made from the labels, so changing the labels, the mask or the
image afterwards drops them (DocumentState.evolve does that). The labels are
kept in step with the shapes: after a vector edit they are the shapes drawn
on the pixel grid, so everything that reads pixels (views, palette counts,
the size of the figure) keeps working at every stage.

Everything that needs the result (the drawing, the export, the statistics)
goes through the functions here, which use the shapes when there are any and
the labels otherwise. So the order of the steps, and which ones a workflow
offers, can change without touching the code that uses the result.
"""
from __future__ import annotations

import numpy as np

from .fit import figure_box
from .model import EXCLUDED, DocumentState, Settings

STAGES = ("image", "mask", "colors", "vector")


def stage(state: DocumentState | None) -> str | None:
    """The furthest stage the document has reached."""
    if state is None or state.source is None:
        return None
    if state.vector is not None:
        return "vector"
    if state.labels is not None and len(state.palette):
        return "colors"
    return "mask"


def figure_box_px(state: DocumentState):
    return figure_box(np.asarray(state.labels) != EXCLUDED)


def build(state: DocumentState, settings: Settings):
    """The Drawing (outline, lines, numbers in mm) of the current stage."""
    from . import vector
    from .vectorize import build_drawing

    if state.vector is None:
        return build_drawing(np.asarray(state.labels), settings)
    box = figure_box_px(state)
    mm = settings.mm_per_px(box[2] - box[0])
    return vector.drawing(state.vector, mm, box, settings.min_font_mm, settings.max_font_mm)


def color_stats(state: DocumentState, mm_per_px: float):
    """(patches, area in cm²) per palette color."""
    from .regions import patch_counts

    n = len(state.palette)
    if state.vector is not None:
        return state.vector.patch_counts(n), state.vector.areas(n) * mm_per_px ** 2 / 100
    labels = np.asarray(state.labels)
    counts = np.bincount(labels.ravel(), minlength=256)[:n]
    return patch_counts(labels, n), counts * mm_per_px ** 2 / 100


def with_vector(state: DocumentState, vm, description: str) -> DocumentState:
    """The state with new shapes: unused colors dropped, labels and mask drawn from the shapes."""
    from . import vector

    used = sorted({c for _, c in vm.faces})
    remap = np.zeros(max(len(state.palette), 1), dtype=np.int64)
    for new, old in enumerate(used):
        remap[old] = new
    vm = vector.remap_colors(vm, remap)
    palette = tuple(state.palette[c] for c in used)
    labels = vector.rasterize(vm)
    return state.evolve(vector=vm, labels=labels, mask=labels != EXCLUDED, palette=palette,
                        description=description)


def vectorize(state: DocumentState, settings: Settings) -> DocumentState:
    from . import vector

    sigma = settings.smooth_px if settings.smooth else 0.0
    vm = vector.vectorize(np.asarray(state.labels), sigma)
    return with_vector(state, vm, "Vectorize")
