"""Data model: settings and immutable document states."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

RGB = tuple[int, int, int]

# Label value for pixels that are not part of the figure (background, painted out).
EXCLUDED = 255


@dataclass
class Settings:
    """Physical output settings. Not part of undo history."""

    width_mm: float = 600.0          # width of the figure (its bounding box, not the image)
    rotation_deg: float = 0.0        # rotation of the figure on the sheet, clockwise
    fit_rotate: bool = True          # "Fit to sheet" may rotate the figure to make it bigger
    sheet_w_mm: float = 640.0
    sheet_h_mm: float = 1220.0
    margin_mm: float = 10.0          # keep this far from the sheet edge
    simplify_mm: float = 0.2         # how far the laser paths may stray from the traced lines
    smooth: bool = True              # smooth the pixel steps out of all paths
    smooth_px: float = 1.5           # smoothing strength (blur radius along the line), px
    curves: bool = True              # laser files: fit Bézier curves to the smoothed paths
    join_lines: bool = True          # laser files: join engraved lines into long strokes
    dxf_curves: str = "spline"       # DXF curves as "spline" entities or flattened "polyline"
    min_font_mm: float = 5.0         # number height range; numbers shrink to fit small regions
    max_font_mm: float = 18.0
    engrave_outline: bool = False    # also engrave the outline (besides cutting it)
    sheet_outline: bool = True       # draw the sheet border (not to be cut) as a reference
    resample_factor: float = 2.0     # for "Scale the image": new pixels per current pixel
    resample_method: str = "lanczos"  # see core.resample.METHODS

    def mm_per_px(self, figure_width_px: int) -> float:
        """Scale for a figure whose bounding box is `figure_width_px` wide."""
        return self.width_mm / max(1, figure_width_px)


@dataclass(frozen=True)
class DocumentState:
    """One undoable snapshot of the document.

    source:  (H, W, 3) RGB working image (scaling changes it, so it is part of history)
    mask:    (H, W) bool, True where the pixel belongs to the figure
    labels:  (H, W) uint8 palette index per pixel, EXCLUDED outside the mask
    palette: colors of the quantized image; color i is painted as number i + 1
    vector:  the figure as colored shapes (core.vector.VectorMap) once vectorized, else None.
             Made from the labels: a change to the source, mask or labels without new
             shapes drops them (see core.pipeline).
    original: the image as opened, when `source` is a scaled copy of it (else None)
    scale:   size of `source` relative to the image as opened, made with `scale_method`
    """

    source: np.ndarray | None = None
    mask: np.ndarray | None = None
    labels: np.ndarray | None = None
    palette: tuple[RGB, ...] = ()
    description: str = ""
    vector: object | None = None
    original: np.ndarray | None = None
    scale: float = 1.0
    scale_method: str = ""

    def __post_init__(self):
        for arr in (self.source, self.mask, self.labels, self.original):
            if arr is not None:
                arr.setflags(write=False)

    def evolve(self, **changes) -> "DocumentState":
        if "vector" not in changes and {"source", "mask", "labels"} & changes.keys():
            changes["vector"] = None  # the shapes no longer match the pixels
        return replace(self, **changes)


def as_rgb(color) -> RGB:
    r, g, b = (int(round(float(c))) for c in color[:3])
    return (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)))


def hex_color(color: RGB) -> str:
    return "#{:02x}{:02x}{:02x}".format(*color)


def palette_array(palette) -> np.ndarray:
    return np.asarray(palette, dtype=np.uint8).reshape(-1, 3)
