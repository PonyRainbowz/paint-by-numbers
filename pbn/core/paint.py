"""Hand edits of the label map: paint a color, the magic brush (fill from the
surroundings), erase, fill a patch.

All functions take and return a (H, W) uint8 label map. EXCLUDED pixels are outside the
piece: painting with `grow` and erasing change which pixels those are, so the caller
updates the mask to match; the other edits leave them alone.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .cleanup import UNKNOWN, fill_unknown
from .model import EXCLUDED
from .regions import FOUR


def paint(labels: np.ndarray, area: np.ndarray, color: int, grow: bool = False) -> np.ndarray:
    """Set the piece's pixels in `area` (bool) to `color`; with `grow` also the pixels
    outside the piece, which then become part of it."""
    labels = np.asarray(labels)
    hit = np.asarray(area, dtype=bool)
    if not grow:
        hit = hit & (labels != EXCLUDED)
    if not hit.any():
        return labels
    out = labels.copy()
    out[hit] = color
    return out


def fix(labels: np.ndarray, area: np.ndarray) -> np.ndarray:
    """Refill the figure's pixels in `area` from the nearest pixels around it.

    Painting over a hole, a speck or a ragged edge makes it disappear into
    the colors next to it. Only colors from inside the figure are used.
    """
    labels = np.asarray(labels)
    inside = labels != EXCLUDED
    hit = np.asarray(area, dtype=bool) & inside
    if not hit.any():
        return labels
    if hit.sum() == inside.sum():
        raise ValueError("Nothing left around the brush to fill from")
    # Work on a window around the brushed area: the fill comes from close by.
    ys, xs = np.nonzero(hit)
    m = 8 + max(np.ptp(ys), np.ptp(xs)) // 2
    y0, y1 = max(0, ys.min() - m), min(labels.shape[0], ys.max() + m + 1)
    x0, x1 = max(0, xs.min() - m), min(labels.shape[1], xs.max() + m + 1)
    sub, sub_hit, sub_in = labels[y0:y1, x0:x1], hit[y0:y1, x0:x1], inside[y0:y1, x0:x1]
    if not (sub_in & ~sub_hit).any():
        sub, sub_hit, sub_in, (y0, y1, x0, x1) = labels, hit, inside, (0, labels.shape[0], 0,
                                                                         labels.shape[1])
    work = sub.astype(np.int16)
    work[sub_hit | ~sub_in] = UNKNOWN
    filled = fill_unknown(work)
    out = labels.copy()
    out[y0:y1, x0:x1][sub_hit] = filled[sub_hit]
    return out


def erase(labels: np.ndarray, area: np.ndarray) -> np.ndarray:
    """Cut `area` out of the piece (its pixels become EXCLUDED)."""
    labels = np.asarray(labels)
    hit = np.asarray(area, dtype=bool) & (labels != EXCLUDED)
    if not hit.any():
        return labels
    out = labels.copy()
    out[hit] = EXCLUDED
    if (out == EXCLUDED).all():
        raise ValueError("That would remove the whole piece")
    return out


def patch_at(labels: np.ndarray, y: int, x: int) -> np.ndarray:
    """Bool mask of the patch (4-connected, one color) under (y, x)."""
    labels = np.asarray(labels)
    lab, _ = ndimage.label(labels == labels[y, x], structure=FOUR)
    return lab == lab[y, x]


def fill_patch(labels: np.ndarray, y: int, x: int, color: int) -> np.ndarray:
    """Give the whole patch under (y, x) another color."""
    labels = np.asarray(labels)
    if labels[y, x] == EXCLUDED:
        return labels
    return paint(labels, patch_at(labels, y, x), color)
