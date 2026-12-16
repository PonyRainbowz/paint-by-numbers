"""Fit smooth cubic Bézier curves to polylines.

A path is a list of segments that join end to start: a line segment is a (2, 2)
array [p0, p1], a cubic Bézier a (4, 2) array [p0, c1, c2, p1]. A path is closed
when its last point equals its first.

The fitting is Schneider's algorithm ("An Algorithm for Automatically Fitting
Digitized Curves", Graphics Gems, 1990): fit one cubic by least squares with
fixed end tangents, improve the parameters with Newton steps, and split at the
point of largest error until every point is within the tolerance. Neighboring
cubics share the tangent at the split, so the curve stays smooth there.
Corners sharper than `corner_deg` are kept sharp.
"""
from __future__ import annotations

import numpy as np

Segment = np.ndarray
Path = list  # list[Segment]


# ---------------------------------------------------------------- path helpers

def path_points(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(start, end) point of a path."""
    return path[0][0], path[-1][-1]


def is_closed(path: Path, eps: float = 1e-6) -> bool:
    a, b = path_points(path)
    return len(path) > 1 and bool(np.all(np.abs(a - b) <= eps))


def reverse_path(path: Path) -> Path:
    return [seg[::-1].copy() for seg in reversed(path)]


def transform_path(path: Path, fn) -> Path:
    """Apply a point transform (an affine one keeps Béziers exact) to every segment."""
    return [fn(seg) for seg in path]


def polyline_path(points) -> Path:
    """A path of straight segments through `points`."""
    p = np.asarray(points, dtype=np.float64)
    return [p[i:i + 2].copy() for i in range(len(p) - 1)]


def bezier_points(seg: np.ndarray, n: int) -> np.ndarray:
    """`n` points along a cubic segment, t = 0..1."""
    t = np.linspace(0.0, 1.0, n)[:, None]
    mt = 1 - t
    return (mt ** 3 * seg[0] + 3 * mt * mt * t * seg[1] + 3 * mt * t * t * seg[2]
            + t ** 3 * seg[3])


def flatten(path: Path, tol: float = 0.05) -> np.ndarray:
    """The path as a polyline, with cubics split until within about `tol`."""
    out = [path[0][0][None]]
    for seg in path:
        if len(seg) == 2:
            out.append(seg[1:])
            continue
        # Control polygon length bounds the curve; pick the count from its deviation.
        dev = max(_point_line_dist(seg[1], seg[0], seg[3]), _point_line_dist(seg[2], seg[0], seg[3]))
        n = int(np.clip(np.ceil(np.sqrt(max(dev, 1e-12) / max(tol, 1e-9)) * 1.5), 1, 200)) + 1
        out.append(bezier_points(seg, n)[1:])
    return np.concatenate(out)


def _point_line_dist(p, a, b) -> float:
    d = b - a
    n = np.hypot(*d)
    if n < 1e-12:
        return float(np.hypot(*(p - a)))
    return float(abs(d[0] * (p - a)[1] - d[1] * (p - a)[0]) / n)


def count_vertices(paths) -> int:
    """Points a controller sees: start points plus one end point per segment."""
    return sum(len(p) + 1 for p in paths)


# ---------------------------------------------------------------- fitting

def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _bez(ctrl, t):
    t = t[:, None]
    mt = 1 - t
    return (mt ** 3 * ctrl[0] + 3 * mt * mt * t * ctrl[1] + 3 * mt * t * t * ctrl[2]
            + t ** 3 * ctrl[3])


def _bez_d1(ctrl, t):
    t = t[:, None]
    mt = 1 - t
    return 3 * (mt * mt * (ctrl[1] - ctrl[0]) + 2 * mt * t * (ctrl[2] - ctrl[1])
                + t * t * (ctrl[3] - ctrl[2]))


def _bez_d2(ctrl, t):
    t = t[:, None]
    return 6 * ((1 - t) * (ctrl[2] - 2 * ctrl[1] + ctrl[0]) + t * (ctrl[3] - 2 * ctrl[2] + ctrl[1]))


def _chord_params(d):
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(d, axis=0), axis=1))])
    return s / s[-1] if s[-1] > 0 else np.linspace(0, 1, len(d))


def _generate(d, u, t1, t2):
    """Least-squares cubic through d[0], d[-1] with end tangents t1 (out) and t2 (in, reversed)."""
    p0, p3 = d[0], d[-1]
    b0, b1, b2, b3 = (1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u * u * (1 - u), u ** 3
    a1, a2 = b1[:, None] * t1, b2[:, None] * t2
    c00, c01, c11 = (a1 * a1).sum(), (a1 * a2).sum(), (a2 * a2).sum()
    tmp = d - ((b0 + b1)[:, None] * p0 + (b2 + b3)[:, None] * p3)
    x0, x1 = (a1 * tmp).sum(), (a2 * tmp).sum()
    det = c00 * c11 - c01 * c01
    seg_len = np.linalg.norm(p3 - p0)
    eps = 1e-6 * seg_len
    if abs(det) > 1e-12:
        al1, al2 = (x0 * c11 - x1 * c01) / det, (c00 * x1 - c01 * x0) / det
    else:
        al1 = al2 = 0.0
    if al1 < eps or al2 < eps or al1 > 2 * seg_len or al2 > 2 * seg_len:
        # Wu/Barsky heuristic. Also for very long handles: such a curve can swing out
        # in a loop between the points while passing close to each, so it gets split.
        al1 = al2 = seg_len / 3
    return np.array([p0, p0 + t1 * al1, p3 + t2 * al2, p3])


def _reparam(d, u, ctrl):
    """One Newton step per point towards the nearest point on the curve."""
    q, q1, q2 = _bez(ctrl, u), _bez_d1(ctrl, u), _bez_d2(ctrl, u)
    diff = q - d
    num = (diff * q1).sum(axis=1)
    den = (q1 * q1).sum(axis=1) + (diff * q2).sum(axis=1)
    step = np.divide(num, den, out=np.zeros_like(num), where=np.abs(den) > 1e-12)
    out = np.clip(u - step, 0.0, 1.0)
    # Parameters must stay ordered; fall back to the old ones if a step broke that.
    return out if np.all(np.diff(out) >= 0) else u


def _max_error(d, u, ctrl):
    err = ((_bez(ctrl, u) - d) ** 2).sum(axis=1)
    i = int(err.argmax())
    return float(err[i]), i


def _fit(d, t1, t2, tol2, depth=0) -> list[np.ndarray]:
    n = len(d)
    if n == 2:
        dist = np.linalg.norm(d[1] - d[0]) / 3
        return [np.array([d[0], d[0] + t1 * dist, d[1] + t2 * dist, d[1]])]
    u = _chord_params(d)
    ctrl = _generate(d, u, t1, t2)
    err, split = _max_error(d, u, ctrl)
    if err < tol2:
        return [ctrl]
    if err < tol2 * 16:
        for _ in range(4):
            u = _reparam(d, u, ctrl)
            ctrl = _generate(d, u, t1, t2)
            err, split = _max_error(d, u, ctrl)
            if err < tol2:
                return [ctrl]
    if depth > 40:
        return [ctrl]
    split = int(np.clip(split, 1, n - 2))
    tc = _unit(d[split - 1] - d[split + 1])
    if not np.any(tc):
        tc = _unit(d[split - 1] - d[split])
    return (_fit(d[:split + 1], t1, tc, tol2, depth + 1)
            + _fit(d[split:], -tc, t2, tol2, depth + 1))


def _even(points: np.ndarray, step: float) -> np.ndarray:
    """The polyline's own points plus extra ones so no gap is longer than `step`."""
    seg = np.diff(points, axis=0)
    n = np.maximum(1, np.ceil(np.hypot(*seg.T) / step)).astype(int)
    if n.max() == 1:
        return points
    parts = [points[i] + seg[i] * (np.arange(k)[:, None] / k) for i, k in enumerate(n)]
    return np.vstack(parts + [points[-1:]])


def _dedupe(points: np.ndarray) -> np.ndarray:
    keep = np.concatenate([[True], np.any(np.abs(np.diff(points, axis=0)) > 1e-9, axis=1)])
    return points[keep]


def fit_beziers(points, tol: float, corner_deg: float = 60.0, keep=()) -> Path:
    """Cubic Bézier path through a polyline, within `tol` of every point.

    The end points, the points at the indices in `keep` and corners where the
    direction turns by more than `corner_deg` are kept exactly; the curve runs
    smoothly through kept points that are not corners. A closed polyline (last
    point equals the first) gives a closed path.
    """
    d = np.asarray(points, dtype=np.float64)
    if len(d) < 2:
        return []
    # Drop repeated points, remapping the kept indices.
    first = np.concatenate([[True], np.any(np.abs(np.diff(d, axis=0)) > 1e-9, axis=1)])
    new_index = np.cumsum(first) - 1
    keep = {int(new_index[k]) for k in keep if 0 <= k < len(d)}
    d = d[first]
    if len(d) < 2:
        return []
    if len(d) == 2:
        return [d.copy()]
    closed = len(d) > 3 and np.allclose(d[0], d[-1])
    m = len(d) - 1 if closed else len(d)  # distinct points (a closed loop repeats point 0)

    # Turning angle at every point; corners turn sharply.
    seg = np.diff(d, axis=0)
    seg /= np.maximum(np.linalg.norm(seg, axis=1, keepdims=True), 1e-12)
    corner = np.zeros(m, dtype=bool)
    if closed:
        cos_turn = (np.vstack([seg[-1:], seg[:-1]]) * seg).sum(axis=1)
        corner[:] = cos_turn < np.cos(np.radians(corner_deg))
    else:
        cos_turn = (seg[:-1] * seg[1:]).sum(axis=1)
        corner[1:-1] = cos_turn < np.cos(np.radians(corner_deg))
    keep = {k % m for k in keep} if closed else keep
    breaks = sorted(set(np.flatnonzero(corner).tolist()) | keep)

    if closed:
        if breaks:  # start the loop at a break so the seam is one of the kept points
            k0 = breaks[0]
            d = np.vstack([d[k0:-1], d[:k0 + 1]])
            corner = np.roll(corner, -k0)
            breaks = sorted((b - k0) % m for b in breaks)
        else:
            breaks = [0]
        breaks = breaks + [m]
        corner = np.append(corner, corner[0])  # the seam, seen from the end
    else:
        breaks = sorted(set([0, len(d) - 1] + breaks))

    def tangent_out(i):
        """Direction leaving point i: one-sided at corners and ends, centered elsewhere."""
        if i == len(d) - 1 or corner[i] or (not closed and i == 0):
            return _unit(d[min(i + 1, len(d) - 1)] - d[i])
        prev = d[i - 1] if i > 0 else d[-2]  # closed loop: the seam's neighbor
        return _unit(d[i + 1] - prev)

    def tangent_in(i):
        """Direction from point i back into the piece that ends there (reversed)."""
        if i == 0 or corner[i] or (not closed and i == len(d) - 1):
            return _unit(d[max(i - 1, 0)] - d[i])
        nxt = d[i + 1] if i < len(d) - 1 else d[1]
        return _unit(d[i - 1] - nxt)

    tol2 = tol * tol
    out: Path = []
    for a, b in zip(breaks[:-1], breaks[1:]):
        piece = d[a:b + 1]
        if len(piece) < 2:
            continue
        if len(piece) == 2:
            out.append(piece.copy())  # straight between two kept points
            continue
        t1, t2 = tangent_out(a), tangent_in(b)
        # Evenly spaced points, so the error check sees the whole stretch.
        piece = _even(piece, max(1.5 * tol, 0.3))
        out += _fit(piece, t1, t2, tol2)
    return out
