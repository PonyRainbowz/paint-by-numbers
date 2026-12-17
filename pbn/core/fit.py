"""Figure extent and the size and rotation that make it as big as the sheet allows.

Coordinates are pixel corners (x, y), y down, the same as the traced boundaries,
so the figure's pixels span [x0, x1) x [y0, y1).
"""
from __future__ import annotations

import cv2
import numpy as np

_CORNERS = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float64)


def figure_box(mask: np.ndarray) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the figure's pixels; the whole image if the mask is empty."""
    mask = np.asarray(mask)
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if len(rows) == 0:
        return 0, 0, mask.shape[1], mask.shape[0]
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def figure_hull(mask: np.ndarray) -> np.ndarray:
    """Convex hull (N, 2) of the figure's pixel corners; the image corners if it is empty."""
    pts = cv2.findNonZero(np.asarray(mask, dtype=np.uint8))
    if pts is None:
        h, w = np.asarray(mask).shape[:2]
        return np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
    centers = cv2.convexHull(pts).reshape(-1, 2).astype(np.float64)
    corners = (centers[:, None, :] + _CORNERS).reshape(-1, 2).astype(np.float32)
    return cv2.convexHull(corners).reshape(-1, 2).astype(np.float64)


def rotation_matrix(deg: float) -> np.ndarray:
    """Rotation by `deg`, clockwise as seen with y pointing down."""
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def rotated_size(points: np.ndarray, deg: float) -> tuple[float, float]:
    """Width and height of the bounding box of `points` rotated by `deg`."""
    q = np.asarray(points, dtype=np.float64) @ rotation_matrix(deg).T
    w, h = np.ptp(q, axis=0)
    return float(w), float(h)


def best_fit(hull: np.ndarray, avail_w: float, avail_h: float, rotate: bool = True,
             step: float = 0.05) -> tuple[float, float]:
    """(angle in degrees, mm per px) that makes the figure as big as fits in avail_w x avail_h.

    Tries every angle in [-90, 90) in `step` degrees. Among angles within 0.01 %
    of the best size, the one closest to unrotated wins, so a figure that gains
    nothing from turning is not turned.
    """
    hull = np.asarray(hull, dtype=np.float64)
    angles = np.round(np.arange(-90.0, 90.0, step), 2) if rotate else np.zeros(1)
    a = np.radians(angles)[:, None]
    x, y = hull[:, 0][None, :], hull[:, 1][None, :]
    rx, ry = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
    w = np.maximum(np.ptp(rx, axis=1), 1e-9)
    h = np.maximum(np.ptp(ry, axis=1), 1e-9)
    scale = np.minimum(avail_w / w, avail_h / h)
    good = np.flatnonzero(scale >= scale.max() * (1 - 1e-4))
    i = good[np.argmin(np.abs(angles[good]))]
    return float(angles[i]) + 0.0, float(scale[i])


def place(points_mm: np.ndarray, angle: float, sheet_w: float, sheet_h: float,
          margin: float):
    """Rotate `points_mm` (x, y; y down) by `angle` and center their bounding box on the
    sheet. Returns (rotation matrix, offset, x, y, width, height, fits): a point p lands at
    R @ p + offset, and (x, y, width, height) is the rotated bounding box on the sheet."""
    R = rotation_matrix(angle)
    q = np.asarray(points_mm, dtype=np.float64) @ R.T
    lo, hi = q.min(axis=0), q.max(axis=0)
    w, h = hi - lo
    x, y = (sheet_w - w) / 2, (sheet_h - h) / 2
    fits = w + 2 * margin <= sheet_w + 1e-6 and h + 2 * margin <= sheet_h + 1e-6
    return R, np.array([x, y]) - lo, float(x), float(y), float(w), float(h), bool(fits)
