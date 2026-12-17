"""The figure mask: which pixels are part of the cut-out piece."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from .cleanup import disk
from .model import EXCLUDED, DocumentState
from .quantize import compact_masked, nearest
from .regions import FOUR


def _border_values(arr: np.ndarray) -> np.ndarray:
    return np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])


def auto_background(image: np.ndarray, tolerance: float) -> np.ndarray:
    """Mask of the figure: everything except the background connected to the image border.

    The background color is the median of the border pixels; pixels within
    `tolerance` (RGB distance) of it that connect to the border are background.
    """
    img = image.astype(np.float32)
    bg = np.median(_border_values(img.reshape(img.shape[0], img.shape[1], 3)), axis=0)
    near = np.linalg.norm(img - bg, axis=2) <= tolerance
    lab, _ = ndimage.label(near, structure=FOUR)
    edge = np.unique(_border_values(lab))
    background = np.isin(lab, edge[edge > 0])
    return ~background


def wand(image: np.ndarray, y: int, x: int, tolerance: float, contiguous: bool = True) -> np.ndarray:
    """Pixels similar in color to (y, x); only the connected area when contiguous."""
    img = image.astype(np.float32)
    near = np.linalg.norm(img - img[y, x], axis=2) <= tolerance
    if not contiguous:
        return near
    lab, _ = ndimage.label(near, structure=FOUR)
    return lab == lab[y, x]


def brush(shape, points, radius: float) -> np.ndarray:
    """Mask of a brush stroke through `points` [(y, x), ...]."""
    canvas = np.zeros(shape[:2], dtype=np.uint8)
    pts = [(int(round(x)), int(round(y))) for y, x in points]
    r = max(1, int(round(radius)))
    if len(pts) == 1:
        cv2.circle(canvas, pts[0], r, 1, -1)
    for a, b in zip(pts, pts[1:]):
        cv2.line(canvas, a, b, 1, 2 * r)
        cv2.circle(canvas, b, r, 1, -1)
    if pts:
        cv2.circle(canvas, pts[0], r, 1, -1)
    return canvas.astype(bool)


def keep_largest(mask: np.ndarray) -> np.ndarray:
    """Only the biggest connected piece; the rest would fall out of the sheet anyway."""
    lab, n = ndimage.label(mask, structure=FOUR)
    if n <= 1:
        return mask
    area = np.bincount(lab.ravel())
    area[0] = 0
    return lab == area.argmax()


def fill_holes(mask: np.ndarray, max_area: int) -> np.ndarray:
    """Fill holes in the figure smaller than `max_area` pixels."""
    lab, n = ndimage.label(~mask, structure=FOUR)
    if n == 0:
        return mask
    area = np.bincount(lab.ravel())
    edge = np.unique(_border_values(lab))
    small = area < max_area
    small[0] = False
    small[edge] = False  # the outside is not a hole
    return mask | small[lab]


def _morph(mask: np.ndarray, radius: int, op) -> np.ndarray:
    se = disk(radius)
    p = se.shape[0]
    padded = np.pad(mask, p, mode="constant", constant_values=False)
    return op(padded, structure=se)[p:-p, p:-p]


def open_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Remove parts of the figure thinner than 2 * radius (too fragile to cut)."""
    return _morph(mask, radius, ndimage.binary_opening) if radius >= 1 else mask


def close_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Fill notches and narrow gaps in the outline."""
    return _morph(mask, radius, ndimage.binary_closing) if radius >= 1 else mask


def apply_mask(state: DocumentState, image: np.ndarray, mask: np.ndarray,
               description: str) -> DocumentState:
    """New state with `mask`. Existing colors are kept; newly included pixels get the
    nearest palette color, and colors left without pixels are dropped."""
    mask = np.asarray(mask, dtype=bool)
    if state.labels is None or not state.palette:
        return state.evolve(mask=mask, description=description)
    labels = np.array(state.labels)
    labels[~mask] = EXCLUDED
    new = mask & (np.asarray(state.labels) == EXCLUDED)
    if new.any():
        labels[new] = nearest(image[new].reshape(-1, 1, 3), state.palette).ravel()
    labels, palette = compact_masked(labels, state.palette)
    return state.evolve(mask=mask, labels=labels, palette=tuple(palette), description=description)
