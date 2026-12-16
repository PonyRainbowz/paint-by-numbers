"""Preview images (RGB uint8) for the canvas and the export."""
from __future__ import annotations

import cv2
import numpy as np

from .model import EXCLUDED, palette_array
from .vectorize import Drawing

OUTLINE_COLOR = (230, 0, 40)
LINE_COLOR = (40, 40, 40)
NUMBER_COLOR = (20, 20, 20)
MISFIT_COLOR = (255, 0, 64)


def checker(shape, size: int = 8) -> np.ndarray:
    yy, xx = np.indices(shape[:2])
    c = ((yy // size + xx // size) % 2).astype(np.uint8)
    img = np.where(c[..., None] == 1, 70, 50).astype(np.uint8)
    return np.repeat(img, 3, axis=2)


def render_labels(labels: np.ndarray, palette) -> np.ndarray:
    """Reduced colors; excluded pixels as a dark checkerboard."""
    labels = np.asarray(labels)
    out = checker(labels.shape)
    inc = labels != EXCLUDED
    if palette:
        out[inc] = palette_array(palette)[labels[inc]]
    return out


def render_mask(image: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Original image with the excluded area dimmed and tinted."""
    if mask is None:
        return image
    out = image.astype(np.float32)
    ex = ~np.asarray(mask)
    out[ex] = out[ex] * 0.25 + np.array([40, 60, 120], dtype=np.float32) * 0.75
    m = np.asarray(mask).astype(np.uint8)
    edge = cv2.dilate(m, np.ones((3, 3), np.uint8)).astype(bool) & ~np.asarray(mask)
    out[edge] = (255, 220, 0)
    return out.astype(np.uint8)


def _poly(img, pts_px, color, thickness, closed=False):
    p = np.round(np.asarray(pts_px) * 16).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [p], closed, color, thickness, cv2.LINE_AA, shift=4)


def render_drawing(drawing: Drawing, labels: np.ndarray, palette, mm_per_px: float,
                   scale: float = 2.0, colored: bool = False,
                   highlight: int | None = None) -> np.ndarray:
    """The paint-by-numbers sheet: regions (white or painted), lines and numbers.

    `scale` is preview pixels per working pixel. `highlight` tints one palette
    color so it is easy to find.
    """
    labels = np.asarray(labels)
    h, w = labels.shape
    H, W = int(round(h * scale)), int(round(w * scale))
    big = cv2.resize(labels, (W, H), interpolation=cv2.INTER_NEAREST)
    inc = big != EXCLUDED
    img = checker((H, W), 12)
    if colored and palette:
        img[inc] = palette_array(palette)[big[inc]]
    else:
        img[inc] = 255
    if highlight is not None:
        sel = big == highlight
        img[sel] = (img[sel] * 0.4 + np.array([255, 200, 0]) * 0.6).astype(np.uint8)
    k = scale / mm_per_px  # mm -> preview px
    t = max(1, int(round(scale * 0.6)))
    for p in drawing.lines:
        _poly(img, p * k, LINE_COLOR, t)
    for p in drawing.outline:
        _poly(img, p * k, OUTLINE_COLOR, t + 1)
    for n in drawing.numbers:
        color = NUMBER_COLOR if n.fits else MISFIT_COLOR
        for s in n.strokes:
            _poly(img, s * k, color, t)
    return img


def render_legend(palette, swatch: int = 60) -> np.ndarray:
    """Color key: number and swatch per palette color."""
    n = len(palette)
    cols = 2 if n > 12 else 1
    rows = (n + cols - 1) // cols
    cell_w = 320
    img = np.full((rows * (swatch + 10) + 10, cols * cell_w, 3), 255, dtype=np.uint8)
    for i, c in enumerate(palette):
        r, col = i % rows, i // rows
        x, y = col * cell_w + 10, r * (swatch + 10) + 10
        cv2.rectangle(img, (x, y), (x + swatch, y + swatch), tuple(int(v) for v in c), -1)
        cv2.rectangle(img, (x, y), (x + swatch, y + swatch), (80, 80, 80), 1)
        text = f"{i + 1}:  #{c[0]:02x}{c[1]:02x}{c[2]:02x}"
        cv2.putText(img, text, (x + swatch + 12, y + swatch // 2 + 9), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 0), 2, cv2.LINE_AA)
    return img
