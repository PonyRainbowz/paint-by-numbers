"""The vector stage: the figure as colored shapes (faces) that tile it exactly.

Coordinates are working-image pixel corners (x, y), y down, the same as the
traced boundaries, so the figure size in mm can still change afterwards.

Neighboring faces share their borders exactly: every edit produces faces
without overlaps, `rebuild` dissolves touching faces of one color into one
and merges slivers away, and all geometry is snapped to a fine grid (GRID)
so shared borders have identical coordinates. The engraved lines are then
the noded union of all face borders, each border once.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import cv2
import numpy as np
import shapely
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import polylabel

from .model import EXCLUDED

GRID = 1 / 1024            # px; exact in binary, far below anything visible
SLIVER_PX2 = 0.5           # faces smaller than this (px²) are merged into a neighbor


def _polys(geom) -> list[Polygon]:
    """The non-empty polygons in any geometry."""
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    out = []
    for g in getattr(geom, "geoms", []):
        out += _polys(g)
    return out


def _areal(geom):
    """Only the polygons of a geometry (overlays can add stray lines and points)."""
    ps = _polys(geom)
    if not ps:
        return Polygon()
    return ps[0] if len(ps) == 1 else shapely.MultiPolygon(ps)


def _inter(a, b):
    """a ∩ b, polygons only."""
    return _areal(shapely.intersection(_areal(a), _areal(b), grid_size=GRID))


def _diff(a, b):
    """a − b, polygons only."""
    return _areal(shapely.difference(_areal(a), _areal(b), grid_size=GRID))


def _union(geoms):
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return Polygon()
    return _areal(shapely.union_all(geoms, grid_size=GRID))


@dataclass(frozen=True, eq=False)
class VectorMap:
    """Faces (polygon, palette index) of the figure, in px. Immutable."""

    faces: tuple                       # ((Polygon, int), ...)
    shape: tuple                       # (h, w) of the working image
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def polygons(self) -> list[Polygon]:
        return [p for p, _ in self.faces]

    @property
    def colors(self) -> np.ndarray:
        return np.array([c for _, c in self.faces], dtype=np.int64)

    def figure(self):
        if "figure" not in self._cache:
            self._cache["figure"] = _union(self.polygons)
        return self._cache["figure"]

    def tree(self) -> shapely.STRtree:
        if "tree" not in self._cache:
            self._cache["tree"] = shapely.STRtree(self.polygons)
        return self._cache["tree"]

    def face_at(self, x: float, y: float) -> int | None:
        """Index of the face containing the point, or None."""
        pt = Point(x, y)
        hits = self.tree().query(pt, predicate="intersects")
        return int(hits[0]) if len(hits) else None

    def neighbors(self, i: int) -> list[tuple[int, float]]:
        """(face index, length of the shared border) for the faces next to face i."""
        p = self.faces[i][0]
        out = []
        for j in self.tree().query(p, predicate="intersects"):
            j = int(j)
            if j == i:
                continue
            shared = shapely.intersection(p.boundary, self.faces[j][0].boundary, grid_size=GRID)
            if shared.length > 0:
                out.append((j, float(shared.length)))
        return out

    def patch_counts(self, n_colors: int) -> np.ndarray:
        return np.bincount(self.colors, minlength=n_colors)[:n_colors] if self.faces else \
            np.zeros(n_colors, dtype=np.int64)

    def areas(self, n_colors: int) -> np.ndarray:
        """Area per color in px²."""
        out = np.zeros(n_colors)
        for p, c in self.faces:
            if c < n_colors:
                out[c] += p.area
        return out


# ---------------------------------------------------------------- building

def _dissolve(faces, shape) -> VectorMap:
    """Union touching faces of one color and split the result into patches."""
    by_color: dict[int, list] = {}
    for p, c in faces:
        by_color.setdefault(c, []).append(p)
    out = [(q, c) for c, ps in sorted(by_color.items()) for q in _polys(_union(ps))]
    return VectorMap(tuple(out), tuple(shape))


def rebuild(faces, shape, sliver: float = SLIVER_PX2, base: VectorMap | None = None) -> VectorMap:
    """An exact tiling from edited faces; see _rebuild_all.

    With `base` (the map the edit started from), faces that are the same
    objects as in `base` and don't touch a changed face are kept as they are,
    and only the changed area is rebuilt. Their borders with it are unchanged,
    so the result is the same, much faster for local edits.
    """
    if base is None:
        return _rebuild_all(faces, shape, sliver)
    known = {(id(p), c) for p, c in base.faces}
    same = [(p, c) for p, c in faces if (id(p), c) in known]
    changed = [(p, c) for p, c in faces if (id(p), c) not in known]
    if not changed and len(same) == len(base.faces):
        return base
    # Faces removed by the edit leave a hole: their neighbors join the rebuilt area too.
    kept_ids = {id(p) for p, _ in same}
    gone = [p for p, _ in base.faces if id(p) not in kept_ids]
    touch = [p for p, _ in changed] + gone
    if not touch:
        return _rebuild_all(faces, shape, sliver)
    zone = shapely.STRtree(touch)
    local, keep = list(changed), []
    for p, c in same:
        hits = zone.query(p, predicate="intersects")
        (local if len(hits) else keep).append((p, c))
    rebuilt = _rebuild_all(local, shape, sliver)
    return VectorMap(tuple(keep) + rebuilt.faces, tuple(shape))


def _rebuild_all(faces, shape, sliver: float = SLIVER_PX2) -> VectorMap:
    """An exact tiling from edited faces.

    All face borders are noded together and polygonized, so neighbors share
    their borders point for point however the faces were computed. Each new
    face takes the color of the input face it lies in (the first one, where
    inputs overlap by rounding). Small gaps between inputs and slivers are
    merged into the neighbor with the longest shared border; bigger areas no
    input covers are holes in the figure. Then touching faces of one color are
    dissolved into one.
    """
    faces = [(_areal(p), int(c)) for p, c in faces if p is not None]
    faces = [(p, c) for p, c in faces if not p.is_empty]
    if not faces:
        return VectorMap((), tuple(shape))
    polys = [p for p, _ in faces]
    tree = shapely.STRtree(polys)
    noded = shapely.union_all([p.boundary for p in polys], grid_size=GRID)
    out = []
    for part in _polys(shapely.polygonize(shapely.get_parts(noded))):
        for q in _polys(shapely.make_valid(part)):
            hits = tree.query(q.representative_point(), predicate="intersects")
            if len(hits):
                out.append((q, faces[int(min(hits))][1]))
            elif q.area < 4 * sliver:
                out.append((q, -1))  # a rounding gap between inputs: filled below
    vm = _dissolve(out, shape)
    for _ in range(4):
        small = [i for i, (p, c) in enumerate(vm.faces) if c == -1 or p.area < sliver]
        if not small:
            break
        merged = _merge_into_neighbors(vm, small)
        vm = _dissolve(merged.faces, shape)
    return VectorMap(tuple((p, c) for p, c in vm.faces if c != -1), tuple(shape))


def _merge_into_neighbors(vm: VectorMap, idxs) -> VectorMap:
    """Give each listed face the color of the neighbor it shares the longest border with.

    Neighbors that are being merged themselves are used only when there is no
    other. A face without neighbors keeps its color. Not dissolved yet.
    """
    idxs = sorted(idxs, key=lambda i: vm.faces[i][0].area)
    merging = set(idxs)
    colors = [c for _, c in vm.faces]
    for i in idxs:
        nb = vm.neighbors(i)
        if not nb:
            continue
        keep = [t for t in nb if t[0] not in merging] or nb
        j = max(keep, key=lambda t: t[1])[0]
        colors[i] = colors[j]
        merging.discard(i)
    return VectorMap(tuple((p, c) for (p, _), c in zip(vm.faces, colors)), vm.shape)


def _faces_from_lines(lines, color_of) -> list:
    """Polygonize noded lines; color each face with color_of(point) (None drops it)."""
    noded = shapely.union_all([LineString(p) for p in lines if len(p) >= 2], grid_size=GRID)
    faces = []
    for poly in _polys(shapely.polygonize(shapely.get_parts(noded))):
        poly = shapely.make_valid(poly)
        for part in _polys(poly):
            c = color_of(part.representative_point())
            if c is not None:
                faces.append((part, c))
    return faces


def vectorize(labels: np.ndarray, sigma_px: float = 1.5) -> VectorMap:
    """Faces from a label map: traced borders, smoothed (junctions fixed), polygonized."""
    from .vectorize import boundary_chains, gaussian_smooth

    labels = np.asarray(labels)
    h, w = labels.shape
    lines = []
    for pts, _ in boundary_chains(labels):
        lines.append(gaussian_smooth(pts, sigma_px) if sigma_px > 0 and len(pts) > 2 else pts)

    def color_of(pt):
        x, y = int(np.clip(np.floor(pt.x), 0, w - 1)), int(np.clip(np.floor(pt.y), 0, h - 1))
        c = int(labels[y, x])
        return None if c == EXCLUDED else c

    return rebuild(_faces_from_lines(lines, color_of), labels.shape)


def rasterize(vm: VectorMap, scale: float = 1.0) -> np.ndarray:
    """Label map of the faces at `scale` output pixels per working pixel."""
    h, w = vm.shape
    H, W = int(round(h * scale)), int(round(w * scale))
    out = np.full((H, W), EXCLUDED, dtype=np.uint8)

    def pts(ring):
        a = np.asarray(ring.coords) * scale - 0.5  # pixel centers sit at .5 in corner coords
        return np.round(a * 16).astype(np.int32).reshape(-1, 1, 2)

    for p, c in vm.faces:
        cv2.fillPoly(out, [pts(p.exterior)] + [pts(r) for r in p.interiors], int(c),
                     lineType=cv2.LINE_8, shift=4)
    return out


# ---------------------------------------------------------------- lines and numbers

def edges(vm: VectorMap) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """(outline rings, engraved lines) in px. Each shared border appears once."""
    if not vm.faces:
        return [], []
    fig = vm.figure()
    every = shapely.union_all([p.boundary for p in vm.polygons], grid_size=GRID)
    inner = shapely.difference(every, fig.boundary, grid_size=GRID)
    merged = shapely.line_merge(inner) if not inner.is_empty else inner
    lines = [np.asarray(g.coords) for g in shapely.get_parts(merged)
             if g.geom_type == "LineString" and len(g.coords) >= 2]
    outline = []
    for poly in _polys(fig):
        outline.append(np.asarray(poly.exterior.coords))
        outline += [np.asarray(r.coords) for r in poly.interiors]
    return outline, lines


def all_chains(vm: VectorMap) -> list[np.ndarray]:
    """Every border (outline and inner) split at the points where three or more meet."""
    every = shapely.union_all([p.boundary for p in vm.polygons], grid_size=GRID)
    merged = shapely.line_merge(every)
    return [np.asarray(g.coords) for g in shapely.get_parts(merged)
            if g.geom_type == "LineString"]


def place_numbers(vm: VectorMap, mm_per_px: float, min_mm: float, max_mm: float):
    """One number per face, at the point farthest from its border, as big as fits."""
    from .vectorize import FILL, Number, _number_height, text_strokes

    numbers = []
    for p, c in vm.faces:
        tol = max(0.05, min(1.0, np.sqrt(p.area) / 50))
        pt = polylabel(p, tolerance=tol)
        r = p.boundary.distance(pt)
        text = str(c + 1)
        hgt = _number_height(text, r * mm_per_px, FILL)
        fits = hgt >= min_mm
        hgt = float(np.clip(hgt, min_mm, max_mm))
        x, y = pt.x * mm_per_px, pt.y * mm_per_px
        numbers.append(Number(x, y, hgt, text, int(c), bool(fits), text_strokes(text, x, y, hgt)))
    return numbers


def number_radius_ok(vm: VectorMap, i: int, mm_per_px: float, min_mm: float) -> bool:
    from .vectorize import FILL, _number_height

    p, c = vm.faces[i]
    pt = polylabel(p, tolerance=max(0.05, min(1.0, np.sqrt(p.area) / 50)))
    return _number_height(str(c + 1), p.boundary.distance(pt) * mm_per_px, FILL) >= min_mm


def drawing(vm: VectorMap, mm_per_px: float, box_px, min_mm: float, max_mm: float):
    """The Drawing (mm) of the faces."""
    from .vectorize import Drawing

    outline, lines = edges(vm)
    h, w = vm.shape
    x0, y0, x1, y1 = box_px
    mm = mm_per_px
    return Drawing(w * mm, h * mm, [o * mm for o in outline], [ln * mm for ln in lines],
                   place_numbers(vm, mm, min_mm, max_mm),
                   (x0 * mm, y0 * mm, x1 * mm, y1 * mm), mm)


# ---------------------------------------------------------------- edits

def _give_to_nearest(region, faces: list, reach: float) -> list:
    """Split `region` among `faces` (list of [polygon, color]), each part to the nearest.

    Faces within `reach` of the region take part; returns the faces with their
    shares added, and the part no face was near as a last item (polygon, None).
    """
    region = shapely.make_valid(region)
    if region.is_empty:
        return faces + [(Polygon(), None)]
    near = region.buffer(reach + 1)
    pts, owner = [], []
    for k, (p, _) in enumerate(faces):
        if not p.intersects(near):
            continue
        border = shapely.intersection(p.boundary, near, grid_size=GRID)
        if border.is_empty:
            continue
        border = shapely.segmentize(border, 0.5)
        for xy in shapely.get_coordinates(border):
            pts.append(tuple(np.round(xy, 6)))
            owner.append(k)
    if not pts:
        return faces + [(region, None)]
    uniq = {}
    for xy, k in zip(pts, owner):
        uniq.setdefault(xy, k)
    pts, owner = list(uniq.keys()), list(uniq.values())
    faces = [list(f) for f in faces]  # faces without a share keep their polygon object
    if len(pts) == 1:
        faces[owner[0]][0] = _union([faces[owner[0]][0], region])
        return [tuple(f) for f in faces] + [(Polygon(), None)]
    cells = shapely.voronoi_polygons(MultiPoint(pts), extend_to=region.envelope.buffer(10),
                                     ordered=True)
    share: dict[int, list] = {}
    for cell, k in zip(shapely.get_parts(cells), owner):
        share.setdefault(k, []).append(cell)
    for k, cs in share.items():
        cell = shapely.union_all([shapely.make_valid(g) for g in cs])
        part = _inter(region, _areal(cell))
        if not part.is_empty:
            faces[k][0] = _union([faces[k][0], part])
    return [tuple(f) for f in faces] + [(Polygon(), None)]


def _color_union(vm: VectorMap, color: int):
    return _union([p for p, c in vm.faces if c == color])


def grow_color(vm: VectorMap, color: int, d: float) -> VectorMap:
    """Color `color` grows by d px into its neighbors (not past the outline)."""
    u = _color_union(vm, color)
    grown = _inter(u.buffer(d, quad_segs=8), vm.figure())
    faces = [(grown, color)]
    for p, c in vm.faces:
        if c != color:
            faces.append((_diff(p, grown) if p.intersects(grown)
                          else p, c))
    return rebuild(faces, vm.shape, base=vm)


def _return_to_neighbors(vm: VectorMap, color: int, keep, removed, reach: float) -> VectorMap:
    """Color `color` keeps `keep`; `removed` goes to the nearest other faces."""
    others = [(p, c) for p, c in vm.faces if c != color]
    shared = _give_to_nearest(removed, others, reach)
    leftover = shared.pop()[0]
    faces = shared + [(_union([keep, leftover]), color)]
    return rebuild(faces, vm.shape, base=vm)


def shrink_color(vm: VectorMap, color: int, d: float) -> VectorMap:
    """Color `color` shrinks by d px; its neighbors take the space. The outline stays."""
    u = _color_union(vm, color)
    others = _union([p for p, c in vm.faces if c != color and p.distance(u) <= d + 1])
    removed = _inter(u, others.buffer(d, quad_segs=8))
    keep = _diff(u, removed)
    return _return_to_neighbors(vm, color, keep, removed, d)


def open_color(vm: VectorMap, color: int, d: float) -> VectorMap:
    """Remove the parts of `color` thinner than 2d; neighbors take them."""
    u = _color_union(vm, color)
    opened = _inter(u.buffer(-d, quad_segs=8).buffer(d, quad_segs=8), u)
    removed = _diff(u, opened)
    return _return_to_neighbors(vm, color, opened, removed, 2 * d)


def close_color(vm: VectorMap, color: int, d: float) -> VectorMap:
    """Fill notches and gaps in `color` narrower than 2d, taking from its neighbors."""
    u = _color_union(vm, color)
    closed = _inter(u.buffer(d, quad_segs=8).buffer(-d, quad_segs=8), vm.figure())
    faces = [(_union([u, closed]), color)]
    for p, c in vm.faces:
        if c != color:
            faces.append((_diff(p, closed) if p.intersects(closed)
                          else p, c))
    return rebuild(faces, vm.shape, base=vm)


def remove_small(vm: VectorMap, min_area: float, color: int | None = None) -> VectorMap:
    """Merge faces smaller than min_area px² into their longest-bordering neighbor."""
    small = [i for i, (p, c) in enumerate(vm.faces)
             if p.area < min_area and (color is None or c == color)]
    if not small:
        return vm
    return rebuild(_merge_into_neighbors(vm, small).faces, vm.shape, base=vm)


def remove_unnumberable(vm: VectorMap, mm_per_px: float, min_mm: float,
                        color: int | None = None) -> VectorMap:
    """Merge faces whose number doesn't fit at min_mm into their neighbors (repeated)."""
    for _ in range(10):
        bad = [i for i, (p, c) in enumerate(vm.faces)
               if (color is None or c == color) and not number_radius_ok(vm, i, mm_per_px, min_mm)]
        if not bad or len(bad) == len(vm.faces):
            break
        new = rebuild(_merge_into_neighbors(vm, bad).faces, vm.shape, base=vm)
        if len(new.faces) == len(vm.faces):
            break
        vm = new
    return vm


def recolor_face(vm: VectorMap, i: int, color: int) -> VectorMap:
    faces = list(vm.faces)
    faces[i] = (faces[i][0], int(color))
    return rebuild(faces, vm.shape, base=vm)


def merge_face(vm: VectorMap, i: int) -> VectorMap:
    return rebuild(_merge_into_neighbors(vm, [i]).faces, vm.shape, base=vm)


def delete_face(vm: VectorMap, i: int) -> VectorMap:
    """Remove the face from the figure (it is cut out or becomes a notch)."""
    if len(vm.faces) <= 1:
        raise ValueError("That would remove the whole figure")
    return rebuild([f for k, f in enumerate(vm.faces) if k != i], vm.shape, base=vm)


def offset_outline(vm: VectorMap, d: float) -> VectorMap:
    """Grow (d > 0) or shrink (d < 0) the whole figure by |d| px."""
    fig = vm.figure()
    if d < 0:
        inner = fig.buffer(d, quad_segs=8)
        faces = [(p if inner.contains(p) else _inter(p, inner), c)
                 for p, c in vm.faces]
        if not any(not p.is_empty for p, _ in faces):
            raise ValueError("That would remove the whole figure")
        return rebuild(faces, vm.shape, base=vm)
    ring = _diff(fig.buffer(d, quad_segs=8), fig)
    shared = _give_to_nearest(ring, list(vm.faces), d)
    shared.pop()
    return rebuild(shared, vm.shape, base=vm)


def smooth_borders(vm: VectorMap, sigma: float, color: int | None = None) -> VectorMap:
    """Smooth the borders again (all, or those of one color); junctions stay put."""
    from .vectorize import gaussian_smooth

    target = _color_union(vm, color).boundary.buffer(GRID * 8) if color is not None else None
    lines = []
    for ch in all_chains(vm):
        if target is not None:
            mid = LineString(ch).interpolate(0.5, normalized=True)
            if not target.contains(mid):
                lines.append(ch)
                continue
        lines.append(gaussian_smooth(ch, sigma) if len(ch) > 2 else ch)

    def color_of(pt):
        i = vm.face_at(pt.x, pt.y)
        return None if i is None else vm.faces[i][1]

    return rebuild(_faces_from_lines(lines, color_of), vm.shape)


def stroke_area(points, radius: float):
    """The area a brush of `radius` px covers along `points` [(x, y), ...]."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 1 or np.allclose(pts, pts[0]):
        return Point(pts[0]).buffer(radius, quad_segs=8)
    line = LineString(pts).simplify(min(0.3, radius / 4))
    return line.buffer(radius, quad_segs=8)


def paint_area(vm: VectorMap, area, color: int, grow_figure: bool = False) -> VectorMap:
    """The area becomes `color`, taken from whatever was there.

    Inside the figure only, unless `grow_figure`: then the part outside the
    figure is added to it as well.
    """
    region = _areal(area) if grow_figure else _inter(area, vm.figure())
    if region.is_empty:
        return vm
    faces = [(region, int(color))]
    for p, c in vm.faces:
        faces.append((_diff(p, region) if p.intersects(region) else p, c))
    return rebuild(faces, vm.shape, base=vm)


def fix_area(vm: VectorMap, area) -> VectorMap:
    """The figure's part of the area goes to the nearest patches around it.

    Painting over a thin connection, a speck or a ragged edge makes it disappear
    into its surroundings. Where nothing is around (the whole patch was covered,
    up to the outline) the old colors stay.
    """
    region = _inter(area, vm.figure())
    if region.is_empty:
        return vm
    rest = [(_diff(p, region) if p.intersects(region) else p, c) for p, c in vm.faces]
    rest = [(p, c) for p, c in rest if not p.is_empty]
    if not rest:
        return vm
    reach = float(np.sqrt(region.area)) + 1.0
    shared = _give_to_nearest(region, rest, reach)
    leftover = shared.pop()[0]
    if not leftover.is_empty:  # back to whatever it was
        for p, c in vm.faces:
            if p.intersects(leftover):
                shared.append((_inter(p, leftover), c))
    return rebuild(shared, vm.shape, base=vm)


def erase_area(vm: VectorMap, area) -> VectorMap:
    """Cut the area out of the figure."""
    region = _inter(area, vm.figure())
    if region.is_empty:
        return vm
    faces = [(_diff(p, region) if p.intersects(region) else p, c) for p, c in vm.faces]
    if not any(not p.is_empty for p, _ in faces):
        raise ValueError("That would remove the whole figure")
    return rebuild(faces, vm.shape, base=vm)


def remap_colors(vm: VectorMap, remap) -> VectorMap:
    """Faces with palette indices passed through `remap` (index array)."""
    return VectorMap(tuple((p, int(remap[c])) for p, c in vm.faces), vm.shape)


# ---------------------------------------------------------------- storage

def to_json(vm: VectorMap) -> str:
    return json.dumps({"shape": list(vm.shape),
                       "faces": [[int(c), shapely.to_wkb(p, hex=True)] for p, c in vm.faces]})


def from_json(text: str) -> VectorMap:
    d = json.loads(text)
    faces = tuple((shapely.from_wkb(w), int(c)) for c, w in d["faces"])
    return VectorMap(faces, tuple(d["shape"]))
