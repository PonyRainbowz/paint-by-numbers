"""Preview images (RGB uint8) for the canvas and the export."""
from __future__ import annotations

import cv2
import numpy as np

from dataclasses import asdict, dataclass, fields

from .model import EXCLUDED, palette_array
from .vectorize import Drawing

OUTLINE_COLOR = (230, 0, 40)
LINE_COLOR = (40, 40, 40)
NUMBER_COLOR = (20, 20, 20)
MISFIT_COLOR = (255, 0, 64)


@dataclass
class ViewStyle:
    """How the canvas shows the excluded area (transparency) and the mask.

    `checker_size` is in working pixels, so the pattern keeps its size relative
    to the image in every view.
    """
    background: str = "checker"            # "checker" or "solid"
    bg_color1: tuple = (50, 50, 50)
    bg_color2: tuple = (70, 70, 70)
    checker_size: int = 8
    mask_color: tuple = (40, 60, 120)
    mask_opacity: float = 0.75             # 0: image unchanged, 1: solid mask color
    show_edge: bool = True
    edge_color: tuple = (255, 220, 0)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ViewStyle":
        names = {f.name for f in fields(cls)}
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in names}
        return cls(**kw)


DEFAULT_STYLE = ViewStyle()


def checker(shape, size: int = 8, style: ViewStyle | None = None) -> np.ndarray:
    """The transparency background: a checkerboard or a solid color."""
    style = style or DEFAULT_STYLE
    h, w = shape[:2]
    c1 = np.array(style.bg_color1, dtype=np.uint8)
    if style.background == "solid":
        return np.broadcast_to(c1, (h, w, 3)).copy()
    c2 = np.array(style.bg_color2, dtype=np.uint8)
    size = max(1, int(round(size)))
    yy, xx = np.indices((h, w))
    c = ((yy // size + xx // size) % 2).astype(bool)
    return np.where(c[..., None], c2, c1).astype(np.uint8)


def render_labels(labels: np.ndarray, palette, style: ViewStyle | None = None,
                  scale: float = 1.0) -> np.ndarray:
    """Reduced colors; excluded pixels as the transparency background.

    `scale` is pixels of `labels` per working pixel (for finer label maps).
    """
    style = style or DEFAULT_STYLE
    labels = np.asarray(labels)
    out = checker(labels.shape, style.checker_size * scale, style)
    inc = labels != EXCLUDED
    if palette:
        out[inc] = palette_array(palette)[labels[inc]]
    return out


def render_mask(image: np.ndarray, mask: np.ndarray | None,
                style: ViewStyle | None = None) -> np.ndarray:
    """Original image with the excluded area tinted in the mask color."""
    style = style or DEFAULT_STYLE
    if mask is None:
        return image
    out = image.astype(np.float32)
    ex = ~np.asarray(mask)
    a = float(np.clip(style.mask_opacity, 0.0, 1.0))
    out[ex] = out[ex] * (1 - a) + np.array(style.mask_color, dtype=np.float32) * a
    if style.show_edge:
        m = np.asarray(mask).astype(np.uint8)
        edge = cv2.dilate(m, np.ones((3, 3), np.uint8)).astype(bool) & ex
        out[edge] = style.edge_color
    return np.round(out).astype(np.uint8)


def _poly(img, pts_px, color, thickness, closed=False):
    p = np.round(np.asarray(pts_px) * 16).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [p], closed, color, thickness, cv2.LINE_AA, shift=4)


def render_drawing(drawing: Drawing, labels: np.ndarray, palette, mm_per_px: float,
                   scale: float = 2.0, colored: bool = False,
                   highlight: int | None = None,
                   style: ViewStyle | None = None,
                   fill: np.ndarray | None = None) -> np.ndarray:
    """The paint-by-numbers sheet: regions (white or painted), lines and numbers.

    `scale` is preview pixels per working pixel. `highlight` tints one palette
    color so it is easy to find.
    """
    labels = np.asarray(labels)
    h, w = labels.shape
    H, W = int(round(h * scale)), int(round(w * scale))
    if fill is not None and fill.shape == (H, W):
        big = fill  # the regions already at preview resolution (smooth shapes)
    else:
        big = cv2.resize(labels, (W, H), interpolation=cv2.INTER_NEAREST)
    inc = big != EXCLUDED
    style = style or DEFAULT_STYLE
    img = checker((H, W), style.checker_size * scale, style)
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
