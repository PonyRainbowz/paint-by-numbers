"""Turn a drawing into laser paths: smooth curves, long strokes, short travel.

Lasers lose time at every path start (travel, acceleration) and many slow down
at every vertex of a polyline. So the laser files get:

- curves: each traced line becomes a few cubic Béziers instead of many short
  straight pieces (see `curves`)
- strokes: lines that meet where colors meet are joined into long strokes,
  continuing into the line that goes on most straight
- order: each stroke starts near where the last one ended (nearest neighbor),
  reversed, or for a closed loop started at another point, when that is closer
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString

from .curves import (Path, fit_beziers, is_closed, polyline_path, reverse_path, count_vertices)
from .model import Settings

KEY_DECIMALS = 4  # endpoints closer than 1e-4 mm count as the same node


@dataclass
class LaserPaths:
    """The paths per layer, in sheet coordinates (mm, y down)."""

    lines: list[Path]
    numbers: list[Path]
    cut: list[Path]
    stats: dict


# ---------------------------------------------------------------- strokes

def _key(p) -> tuple:
    return (round(float(p[0]), KEY_DECIMALS), round(float(p[1]), KEY_DECIMALS))


def _out_tangent(path: Path, end: int) -> np.ndarray:
    """Unit direction from the path's end (0: start, 1: end) into the path."""
    seg = path[0] if end == 0 else path[-1][::-1]
    for q in seg[1:]:
        v = q - seg[0]
        n = np.hypot(*v)
        if n > 1e-9:
            return v / n
    return np.zeros(2)


def join_strokes(paths: list[Path]) -> list[Path]:
    """Join open paths that share end points into as few strokes as possible.

    At each node the incoming lines are paired up, the straightest
    continuations first; with an odd count one line ends there. Every line is
    used once, so nothing is drawn twice. Closed paths stay as they are.
    """
    closed = [p for p in paths if p and is_closed(p)]
    open_ = [p for p in paths if p and not is_closed(p)]
    ends: dict[tuple, list[tuple[int, int]]] = {}
    for i, p in enumerate(open_):
        ends.setdefault(_key(p[0][0]), []).append((i, 0))
        ends.setdefault(_key(p[-1][-1]), []).append((i, 1))

    link: dict[tuple[int, int], tuple[int, int]] = {}
    for half in ends.values():
        if len(half) < 2:
            continue
        tang = [_out_tangent(open_[i], e) for i, e in half]
        pairs = []
        for a in range(len(half)):
            for b in range(a + 1, len(half)):
                if half[a][0] == half[b][0]:
                    continue  # both ends of one line: that would close it on itself
                pairs.append((float(tang[a] @ tang[b]), a, b))  # -1 = straight on
        used = set()
        for _, a, b in sorted(pairs):
            if a in used or b in used:
                continue
            used.update((a, b))
            link[half[a]] = half[b]
            link[half[b]] = half[a]

    visited = [False] * len(open_)
    strokes: list[Path] = []

    def walk(i: int, enter: int) -> Path:
        out: Path = []
        while True:
            visited[i] = True
            out += open_[i] if enter == 0 else reverse_path(open_[i])
            nxt = link.get((i, 1 - enter))
            if nxt is None or visited[nxt[0]]:
                return out
            i, enter = nxt

    for i in range(len(open_)):  # strokes with free ends first
        for e in (0, 1):
            if not visited[i] and (i, e) not in link:
                strokes.append(walk(i, e))
    for i in range(len(open_)):  # what is left are loops
        if not visited[i]:
            strokes.append(walk(i, 0))
    return strokes + closed


# ---------------------------------------------------------------- order

def _rotate_closed(path: Path, k: int) -> Path:
    """The closed path started at the start point of segment k."""
    return path[k:] + path[:k]


def order_paths(paths: list[Path], start=(0.0, 0.0)) -> tuple[list[Path], np.ndarray]:
    """Nearest-neighbor order. Returns the ordered paths and the end point."""
    if not paths:
        return [], np.asarray(start, dtype=np.float64)
    cand_pt, cand_path, cand_mode = [], [], []  # mode: -1 reversed, k >= 0 start segment
    for i, p in enumerate(paths):
        if is_closed(p):
            for k, seg in enumerate(p):
                cand_pt.append(seg[0])
                cand_path.append(i)
                cand_mode.append(k)
        else:
            cand_pt += [p[0][0], p[-1][-1]]
            cand_path += [i, i]
            cand_mode += [0, -1]
    pts = np.asarray(cand_pt)
    owner = np.asarray(cand_path)
    alive = np.ones(len(pts), dtype=bool)
    cur = np.asarray(start, dtype=np.float64)
    out = []
    mode_arr = np.asarray(cand_mode)
    for _ in range(len(paths)):
        if alive.sum() * 2 < len(alive):  # drop used candidates now and then
            pts, owner, mode_arr = pts[alive], owner[alive], mode_arr[alive]
            alive = alive[alive]
        d = ((pts - cur) ** 2).sum(axis=1)
        d[~alive] = np.inf
        c = int(d.argmin())
        i, mode = int(owner[c]), int(mode_arr[c])
        p = paths[i]
        if mode == -1:
            p = reverse_path(p)
        elif mode > 0:
            p = _rotate_closed(p, mode)
        out.append(p)
        cur = p[-1][-1]
        alive[owner == i] = False
    return out, cur


def travel_length(paths: list[Path], start=(0.0, 0.0)) -> float:
    cur, total = np.asarray(start, dtype=np.float64), 0.0
    for p in paths:
        total += float(np.hypot(*(p[0][0] - cur)))
        cur = p[-1][-1]
    return total


# ---------------------------------------------------------------- the whole drawing

def laser_paths(drawing, settings: Settings, to_sheet) -> LaserPaths:
    """Paths per layer for `drawing`, placed on the sheet by `to_sheet` (an affine map)."""
    tol = settings.simplify_mm

    def fitted(polylines, junctions=frozenset()):
        out = []
        for pl in polylines:
            pts = to_sheet(pl)
            if len(pts) < 2:
                continue
            keep = [i for i, p in enumerate(pl) if _key(p) in junctions] if junctions else []
            if settings.curves and settings.smooth:
                path = fit_beziers(pts, tol, keep=keep)
            elif settings.smooth and len(pts) > 2:
                # Straight segments only: simplify, but keep the junctions exactly.
                path = []
                bounds = sorted(set([0, len(pts) - 1] + keep))
                for a, b in zip(bounds[:-1], bounds[1:]):
                    sub = LineString(pts[a:b + 1]).simplify(tol, preserve_topology=False)
                    path += polyline_path(np.asarray(sub.coords))
            else:
                path = polyline_path(pts)
            if path:
                out.append(path)
        return out

    lines = fitted(drawing.lines)
    # Points where engraved lines meet the outline: the cut must pass exactly through them.
    junctions = frozenset(_key(p[i]) for p in drawing.lines if len(p) for i in (0, -1))
    outline = fitted(drawing.outline, junctions)
    numbers = [polyline_path(to_sheet(s)) for n in drawing.numbers for s in n.strokes
               if len(s) >= 2]

    before = {
        "paths": len(drawing.lines) + len(drawing.outline) * (2 if settings.engrave_outline else 1)
        + sum(len(n.strokes) for n in drawing.numbers),
        "vertices": sum(len(p) for p in drawing.lines) + sum(len(s) for n in drawing.numbers
                                                            for s in n.strokes)
        + sum(len(p) for p in drawing.outline) * (2 if settings.engrave_outline else 1),
    }
    engrave = lines + (outline if settings.engrave_outline else [])
    if settings.join_lines:
        engrave = join_strokes(engrave)
    engrave, cur = order_paths(engrave)
    numbers, cur = order_paths(numbers, cur)
    cut, _ = order_paths(outline, cur)
    after = {"paths": len(engrave) + len(numbers) + len(cut),
             "vertices": count_vertices(engrave) + count_vertices(numbers) + count_vertices(cut)}
    return LaserPaths(engrave, numbers, cut, {"before": before, "after": after})
