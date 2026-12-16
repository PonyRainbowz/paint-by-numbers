"""Turn the label map into vector paths in millimeters.

- outline: the boundary of the figure (cut)
- lines:   the boundaries between color regions inside the figure (engrave)
- numbers: one number per region, drawn with a single-stroke font (engrave)

Boundaries are traced along the pixel edges, so two neighboring regions share
one line (no double engraving). Lines are split at junctions, where three or
more regions meet; smoothing keeps the junction points fixed so lines still meet.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage
from shapely.geometry import LineString, MultiLineString
from shapely.ops import linemerge

from .fit import figure_box
from .model import EXCLUDED, Settings
from .regions import label_regions

# ---------------------------------------------------------------- font

# Single-stroke digits on a 4 x 6 grid (y down). Each glyph is a list of polylines.
GLYPH_W, GLYPH_H, ADVANCE = 4.0, 6.0, 5.0
_GLYPHS = {
    "0": [[(1, 0), (3, 0), (4, 1), (4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0)]],
    "1": [[(1, 1), (2, 0), (2, 6)], [(1, 6), (3, 6)]],
    "2": [[(0, 1), (1, 0), (3, 0), (4, 1), (4, 2), (0, 6), (4, 6)]],
    "3": [[(0, 0), (4, 0), (2, 2.5), (3, 2.5), (4, 3.5), (4, 5), (3, 6), (1, 6), (0, 5)]],
    "4": [[(3, 6), (3, 0), (0, 4), (4, 4)]],
    "5": [[(4, 0), (0, 0), (0, 2.5), (3, 2.5), (4, 3.5), (4, 5), (3, 6), (1, 6), (0, 5)]],
    "6": [[(3.5, 0), (2, 0), (0, 2), (0, 5), (1, 6), (3, 6), (4, 5), (4, 3.5), (3, 2.5),
           (1, 2.5), (0, 3.5)]],
    "7": [[(0, 0), (4, 0), (1.5, 6)]],
    "8": [[(1, 0), (3, 0), (4, 1), (4, 2), (3, 3), (1, 3), (0, 2), (0, 1), (1, 0)],
          [(1, 3), (3, 3), (4, 4), (4, 5), (3, 6), (1, 6), (0, 5), (0, 4), (1, 3)]],
    "9": [[(0.5, 6), (2, 6), (4, 4), (4, 1), (3, 0), (1, 0), (0, 1), (0, 2.5), (1, 3.5),
           (3, 3.5), (4, 2.5)]],
}


def text_width(text: str, height: float) -> float:
    return (ADVANCE * len(text) - (ADVANCE - GLYPH_W)) * height / GLYPH_H


def text_strokes(text: str, cx: float, cy: float, height: float) -> list[np.ndarray]:
    """Polylines for `text` centered on (cx, cy)."""
    s = height / GLYPH_H
    x0 = cx - text_width(text, height) / 2
    y0 = cy - height / 2
    out = []
    for i, ch in enumerate(text):
        for stroke in _GLYPHS[ch]:
            p = np.asarray(stroke, dtype=np.float64) * s
            out.append(p + (x0 + i * ADVANCE * s, y0))
    return out


# ---------------------------------------------------------------- data

@dataclass
class Number:
    x: float            # center, mm
    y: float
    height: float       # text height, mm
    text: str
    color: int          # palette index
    fits: bool          # False when the number had to be bigger than the region allows
    strokes: list[np.ndarray] = field(default_factory=list)


@dataclass
class Drawing:
    """Vector drawing of the figure in mm, origin at the image's top-left corner."""

    width_mm: float             # the whole image
    height_mm: float
    outline: list[np.ndarray]   # (N, 2); closed paths repeat their first point at the end
    lines: list[np.ndarray]
    numbers: list[Number]
    bounds: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # figure x0, y0, x1, y1
    mm_per_px: float = 1.0
    mirrored: bool = False      # mirrored an odd number of times (rotations turn the other way)

    @property
    def figure_size(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.bounds
        return x1 - x0, y1 - y0

    @property
    def misfits(self) -> int:
        return sum(not n.fits for n in self.numbers)


def mirror_drawing(drawing: Drawing, horizontal: bool = True,
                   vertical: bool = False) -> Drawing:
    """The drawing mirrored left-right and/or top-bottom.

    The outline and the lines are mirrored exactly, so the cut pieces of a
    normal and a mirrored copy match. Each number moves to its mirrored spot
    but is redrawn unmirrored, so it still reads correctly.
    """
    sx, sy = (-1.0 if horizontal else 1.0), (-1.0 if vertical else 1.0)
    ox = drawing.width_mm if horizontal else 0.0
    oy = drawing.height_mm if vertical else 0.0

    def flip(p):
        p = np.asarray(p, dtype=float)
        return np.column_stack((ox + sx * p[:, 0], oy + sy * p[:, 1]))

    numbers = []
    for n in drawing.numbers:
        x, y = ox + sx * n.x, oy + sy * n.y
        numbers.append(Number(x, y, n.height, n.text, n.color, n.fits,
                              text_strokes(n.text, x, y, n.height)))
    x0, y0, x1, y1 = drawing.bounds
    if horizontal:
        x0, x1 = ox - x1, ox - x0
    if vertical:
        y0, y1 = oy - y1, oy - y0
    return Drawing(drawing.width_mm, drawing.height_mm, [flip(p) for p in drawing.outline],
                   [flip(p) for p in drawing.lines], numbers, (x0, y0, x1, y1),
                   drawing.mm_per_px, drawing.mirrored != (horizontal != vertical))


def mirror_labels(labels: np.ndarray, horizontal: bool = True,
                  vertical: bool = False) -> np.ndarray:
    labels = np.asarray(labels)
    if horizontal:
        labels = labels[:, ::-1]
    if vertical:
        labels = labels[::-1, :]
    return np.ascontiguousarray(labels)


# ---------------------------------------------------------------- boundary tracing

def boundary_chains(labels: np.ndarray) -> list[tuple[np.ndarray, bool]]:
    """Trace region boundaries along pixel edges.

    Returns [(points, is_outline)], points (N, 2) as (x, y) pixel-corner
    coordinates. Chains end at junctions; closed loops repeat their first point.
    is_outline: the chain separates the figure from the excluded area.
    """
    P = np.pad(labels, 1, constant_values=EXCLUDED)
    cw = P.shape[1] + 1  # corners per row
    # Vertical edges between P[y, x] and P[y, x + 1]: corner (y, x+1) -> (y+1, x+1).
    a, b = P[:, :-1], P[:, 1:]
    vy, vx = np.nonzero(a != b)
    v_out = (a[vy, vx] == EXCLUDED) | (b[vy, vx] == EXCLUDED)
    # Horizontal edges between P[y, x] and P[y + 1, x]: corner (y+1, x) -> (y+1, x+1).
    a, b = P[:-1, :], P[1:, :]
    hy, hx = np.nonzero(a != b)
    h_out = (a[hy, hx] == EXCLUDED) | (b[hy, hx] == EXCLUDED)

    u = np.concatenate([vy * cw + vx + 1, (hy + 1) * cw + hx]).astype(np.int64)
    v = np.concatenate([(vy + 1) * cw + vx + 1, (hy + 1) * cw + hx + 1]).astype(np.int64)
    kind = np.concatenate([v_out, h_out])
    n_edges = len(u)
    if n_edges == 0:
        return []

    # Incidence lists (CSR) per corner node.
    ends = np.concatenate([u, v])
    eids = np.concatenate([np.arange(n_edges), np.arange(n_edges)])
    order = np.argsort(ends, kind="stable")
    ends, eids = ends[order], eids[order]
    nodes, start, deg = np.unique(ends, return_index=True, return_counts=True)
    node_pos = {int(n): (int(s), int(d)) for n, s, d in zip(nodes, start, deg)}
    u_l, v_l, e_l = u.tolist(), v.tolist(), eids.tolist()
    visited = bytearray(n_edges)

    def walk(n: int, e: int) -> list[int]:
        path = [n]
        while True:
            visited[e] = 1
            n = v_l[e] if u_l[e] == n else u_l[e]
            path.append(n)
            s, d = node_pos[n]
            if d != 2:
                return path
            e1, e2 = e_l[s], e_l[s + 1]
            e = e2 if e1 == e else e1
            if visited[e]:
                return path  # closed loop

    chains = []
    for n, (s, d) in node_pos.items():
        if d == 2:
            continue
        for e in e_l[s:s + d]:
            if not visited[e]:
                chains.append((walk(n, e), bool(kind[e])))
    for e in range(n_edges):
        if not visited[e]:
            chains.append((walk(u_l[e], e), bool(kind[e])))

    out = []
    for path, outline in chains:
        p = np.asarray(path, dtype=np.int64)
        pts = np.stack([p % cw - 1, p // cw - 1], axis=1).astype(np.float64)
        out.append((pts, outline))
    return out


# ---------------------------------------------------------------- smoothing

def _resample(points: np.ndarray, step: float) -> np.ndarray:
    """Points evenly spaced along the polyline, about `step` apart; ends kept."""
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    n = max(2, int(np.ceil(s[-1] / step)) + 1)
    t = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(t, s, points[:, 0]), np.interp(t, s, points[:, 1])])


def gaussian_smooth(points: np.ndarray, sigma: float) -> np.ndarray:
    """Blur a pixel-edge polyline along its length, removing the pixel steps.

    Open lines keep their end points exactly (they are junctions shared with
    other lines); closed loops are blurred all the way round. Returns points
    about 1 unit (px) apart.
    """
    points = np.asarray(points, dtype=np.float64)
    closed = len(points) > 3 and np.allclose(points[0], points[-1])
    r = _resample(points, 0.5)
    if len(r) < 3 or sigma <= 0:
        return points
    step = np.hypot(*(r[1] - r[0]))
    sg = sigma / max(step, 1e-9)
    if closed:
        out = ndimage.gaussian_filter1d(r[:-1], sg, axis=0, mode="wrap")
        out = np.vstack([out, out[:1]])
    else:
        # Point-reflect past the ends so they stay put and the line runs straight into them.
        k = min(int(4 * sg) + 1, len(r) - 1)
        pad = np.vstack([2 * r[0] - r[k:0:-1], r, 2 * r[-1] - r[-2:-k - 2:-1]])
        out = ndimage.gaussian_filter1d(pad, sg, axis=0, mode="nearest")[k:-k]
        out[0], out[-1] = r[0], r[-1]
    keep = np.arange(0, len(out), 2)
    if keep[-1] != len(out) - 1:
        keep = np.append(keep, len(out) - 1)
    return out[keep]


def smooth_path(points: np.ndarray, tol_px: float, sigma_px: float) -> np.ndarray:
    """Smoothed (sigma_px > 0) or simplified (Douglas-Peucker, tol_px) path."""
    if sigma_px > 0 and len(points) > 2:
        points = gaussian_smooth(points, sigma_px)
        return np.asarray(LineString(points).simplify(0.05, preserve_topology=False).coords)
    if len(points) > 2:
        points = np.asarray(LineString(points).simplify(tol_px, preserve_topology=False).coords)
    return points


# ---------------------------------------------------------------- numbers

def _inscribed(labels: np.ndarray):
    """Per region: (region id, color, center y, center x, radius) of its largest
    inscribed circle, in pixels. Also returns the region map."""
    region_map, color = label_regions(labels)
    out = []
    for rid, sl in enumerate(ndimage.find_objects(region_map + 1)):
        if sl is None or color[rid] == EXCLUDED:
            continue
        sub = np.pad(region_map[sl] == rid, 1)
        dist = cv2.distanceTransform(sub.astype(np.uint8), cv2.DIST_L2, 5)
        iy, ix = np.unravel_index(int(dist.argmax()), dist.shape)
        r = max(0.0, float(dist[iy, ix]) - 0.5)
        out.append((rid, int(color[rid]), sl[0].start + iy - 1 + 0.5,
                    sl[1].start + ix - 1 + 0.5, r))
    return region_map, out


def _number_height(text: str, r_mm: float, fill: float) -> float:
    """Largest text height whose box fits in a circle of radius r_mm * fill."""
    return 2 * r_mm * fill / np.hypot(text_width(text, 1.0), 1.0)


FILL = 0.85


def place_numbers(labels: np.ndarray, mm_per_px: float, min_mm: float, max_mm: float,
                  fill: float = FILL) -> list[Number]:
    """One number per region, at the point farthest from its edges, as big as fits."""
    numbers = []
    for _, c, cy, cx, r in _inscribed(labels)[1]:
        text = str(c + 1)
        h = _number_height(text, r * mm_per_px, fill)
        fits = h >= min_mm
        h = float(np.clip(h, min_mm, max_mm))
        x, y = cx * mm_per_px, cy * mm_per_px
        numbers.append(Number(x, y, h, text, c, bool(fits), text_strokes(text, x, y, h)))
    return numbers


def remove_unnumberable(labels: np.ndarray, mm_per_px: float, min_mm: float,
                        target: int | None = None, fill: float = FILL) -> np.ndarray:
    """Fill regions whose number does not fit at `min_mm` with the surrounding colors."""
    from .cleanup import UNKNOWN, fill_unknown

    out = labels
    # Filling can leave new slivers, so repeat until none are left (or nothing changes).
    for _ in range(30):
        region_map, info = _inscribed(out)
        small = [rid for rid, c, _, _, r in info
                 if (target is None or c == target)
                 and _number_height(str(c + 1), r * mm_per_px, fill) < min_mm]
        if not small:
            break
        if len(small) == len(info):
            # Every patch is too small: keep the roomiest one so there is something to
            # fill from (its number stays red; the figure is too small for this height).
            small.remove(max(info, key=lambda t: t[4])[0])
            if not small:
                break
        work = out.astype(np.int16)
        bad = np.zeros(int(region_map.max()) + 1, dtype=bool)
        bad[small] = True
        hit = bad[region_map]
        work[hit] = UNKNOWN
        filled = fill_unknown(work)
        # Excluded pixels never spread into the figure.
        inside = labels != EXCLUDED
        leak = inside & (filled == EXCLUDED)
        if leak.any():
            work2 = filled.astype(np.int16)
            work2[leak | ~inside] = UNKNOWN
            filled = fill_unknown(work2)
            filled[~inside] = EXCLUDED
        if np.array_equal(filled, out):
            break
        out = filled
    return out


# ---------------------------------------------------------------- drawing

def build_drawing(labels: np.ndarray, settings: Settings) -> Drawing:
    labels = np.asarray(labels)
    x0, y0, x1, y1 = figure_box(labels != EXCLUDED)
    mm = settings.mm_per_px(x1 - x0)
    tol_px = settings.simplify_mm / mm
    sigma = settings.smooth_px if settings.smooth else 0.0
    outline, lines = [], []
    for pts, is_outline in boundary_chains(labels):
        (outline if is_outline else lines).append(smooth_path(pts, tol_px, sigma) * mm)

    # Join outline pieces (split where inner lines meet the edge) into closed paths.
    if outline:
        merged = linemerge(MultiLineString([LineString(p) for p in outline if len(p) >= 2]))
        geoms = merged.geoms if hasattr(merged, "geoms") else [merged]
        outline = [np.asarray(g.coords) for g in geoms]

    numbers = place_numbers(labels, mm, settings.min_font_mm, settings.max_font_mm)
    h, w = labels.shape
    return Drawing(w * mm, h * mm, outline, lines, numbers,
                   (x0 * mm, y0 * mm, x1 * mm, y1 * mm), mm)
