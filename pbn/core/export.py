"""Write the laser file (SVG, DXF), previews and the color key."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from .fit import rotation_matrix
from .model import DocumentState, Settings, hex_color
from .curves import flatten, is_closed
from .regions import patch_counts
from .toolpath import LaserPaths, laser_paths, travel_length
from .vectorize import Drawing, build_drawing, mirror_drawing, mirror_labels

CUT_COLOR = "#ff0000"       # cut through: the outline of the figure
LINES_COLOR = "#0000ff"     # engrave: region boundaries
NUMBERS_COLOR = "#000000"   # engrave: numbers
SHEET_COLOR = "#00c000"     # reference only: the plywood sheet, do not output


@dataclass
class ExportOptions:
    svg: bool = True
    dxf: bool = True
    previews: bool = True
    mirror: str = ""            # "", "horizontal" (left-right) or "vertical" (top-bottom)
    also_unmirrored: bool = False  # with mirror: also write the normal files
    pdf_key: bool = True        # A4 color key PDF to print


@dataclass
class Placement:
    """Where the figure sits on the sheet (mm): rotated, then centered."""

    angle: float            # clockwise degrees
    matrix: np.ndarray      # rotation
    offset: np.ndarray      # added after rotating
    x: float                # top-left of the rotated figure's bounding box on the sheet
    y: float
    width: float            # size of the rotated figure's bounding box
    height: float
    fits: bool

    def apply(self, points) -> np.ndarray:
        """Drawing coordinates (mm) to sheet coordinates (mm)."""
        return np.asarray(points, dtype=np.float64) @ self.matrix.T + self.offset


def placement(drawing: Drawing, settings: Settings) -> Placement:
    """Rotate the figure by the set angle and center it on the sheet.

    A mirrored drawing turns the other way, so it lands in the same footprint.
    """
    angle = -settings.rotation_deg if drawing.mirrored else settings.rotation_deg
    R = rotation_matrix(angle)
    if drawing.outline:
        pts = np.concatenate([np.asarray(p, dtype=np.float64) for p in drawing.outline])
    else:
        x0, y0, x1, y1 = drawing.bounds
        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    q = pts @ R.T
    lo, hi = q.min(axis=0), q.max(axis=0)
    w, h = hi - lo
    x = (settings.sheet_w_mm - w) / 2
    y = (settings.sheet_h_mm - h) / 2
    m = settings.margin_mm
    fits = (w + 2 * m <= settings.sheet_w_mm + 1e-6
            and h + 2 * m <= settings.sheet_h_mm + 1e-6)
    return Placement(angle, R, np.array([x, y]) - lo, float(x), float(y), float(w), float(h),
                     bool(fits))


def _fmt(v: float) -> str:
    return f"{v:.3f}".rstrip("0").rstrip(".")


def _svg_d(path) -> str:
    """SVG path data: M, then L for straight segments and C for cubic Béziers."""
    def pt(p):
        return f"{_fmt(p[0])},{_fmt(p[1])}"

    parts = [f"M {pt(path[0][0])}"]
    closed = is_closed(path)
    for i, seg in enumerate(path):
        last = closed and i == len(path) - 1
        if len(seg) == 2:
            if not last:
                parts.append(f"L {pt(seg[1])}")
        else:
            parts.append(f"C {pt(seg[1])} {pt(seg[2])} {pt(seg[3])}")
    return " ".join(parts) + (" Z" if closed else "")


def laser_paths_for(drawing: Drawing, settings: Settings) -> LaserPaths:
    return laser_paths(drawing, settings, placement(drawing, settings).apply)


def write_svg(path: str, drawing: Drawing, settings: Settings,
              paths: LaserPaths | None = None) -> None:
    paths = paths or laser_paths_for(drawing, settings)
    w, h = settings.sheet_w_mm, settings.sheet_h_mm
    sw = 'stroke-width="0.1" fill="none" stroke-linecap="round" stroke-linejoin="round"'
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_fmt(w)}mm" height="{_fmt(h)}mm" '
        f'viewBox="0 0 {_fmt(w)} {_fmt(h)}">',
        '<desc>Paint by numbers. Red: cut. Blue: engrave lines. Black: engrave numbers. '
        'Green: sheet outline, reference only. Paths are in engraving order.</desc>',
    ]
    if settings.sheet_outline:
        out.append(f'<g id="sheet" stroke="{SHEET_COLOR}" {sw}>'
                   f'<rect x="0" y="0" width="{_fmt(w)}" height="{_fmt(h)}"/></g>')
    for gid, color, group in (("engrave_lines", LINES_COLOR, paths.lines),
                              ("engrave_numbers", NUMBERS_COLOR, paths.numbers),
                              ("cut", CUT_COLOR, paths.cut)):
        out.append(f'<g id="{gid}" stroke="{color}" {sw}>')
        out += [f'<path d="{_svg_d(p)}"/>' for p in group]
        out.append("</g>")
    out.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def write_dxf(path: str, drawing: Drawing, settings: Settings,
              paths: LaserPaths | None = None) -> None:
    """DXF in mm, y up. Curves become SPLINE entities, or polylines with `dxf_curves`
    set to "polyline"; paths of straight segments are LWPOLYLINEs."""
    import ezdxf
    from ezdxf.math import Bezier4P, Vec3, bezier_to_bspline

    paths = paths or laser_paths_for(drawing, settings)
    doc = ezdxf.new("R2010", setup=True)
    doc.units = ezdxf.units.MM
    doc.header["$INSUNITS"] = ezdxf.units.MM
    doc.layers.add("CUT", color=1)
    doc.layers.add("ENGRAVE_LINES", color=5)
    doc.layers.add("ENGRAVE_NUMBERS", color=7)
    doc.layers.add("SHEET", color=3)
    msp = doc.modelspace()
    H = settings.sheet_h_mm

    def dxf_pts(seg):
        return [(float(x), float(H - y)) for x, y in seg]

    def add(p, layer):
        attribs = {"layer": layer}
        curved = any(len(seg) == 4 for seg in p)
        if curved and settings.dxf_curves == "spline":
            cubics = []
            for seg in p:
                if len(seg) == 2:  # a straight piece as a cubic with control points on it
                    a, b = seg
                    seg = np.array([a, a + (b - a) / 3, a + 2 * (b - a) / 3, b])
                cubics.append(Bezier4P([Vec3(x, y, 0) for x, y in dxf_pts(seg)]))
            spline = msp.add_spline(dxfattribs=attribs)
            spline.apply_construction_tool(bezier_to_bspline(cubics))
            return
        pts = flatten(p, 0.02) if curved else np.vstack([p[0][:1]] + [seg[1:] for seg in p])
        closed = is_closed(p)
        if closed:
            pts = pts[:-1]
        msp.add_lwpolyline(dxf_pts(pts), close=closed, dxfattribs=attribs)

    if settings.sheet_outline:
        msp.add_lwpolyline([(0, 0), (settings.sheet_w_mm, 0), (settings.sheet_w_mm, H), (0, H)],
                           close=True, dxfattribs={"layer": "SHEET"})
    for p in paths.lines:
        add(p, "ENGRAVE_LINES")
    for p in paths.numbers:
        add(p, "ENGRAVE_NUMBERS")
    for p in paths.cut:
        add(p, "CUT")
    doc.saveas(path)


def export(state: DocumentState, settings: Settings, out_dir: str, name: str,
           options: ExportOptions | None = None, drawing: Drawing | None = None) -> list[str]:
    """Write all files. Returns the list of written files.

    With `options.mirror`, the files get a `_mirrored` suffix; with
    `options.also_unmirrored`, the normal files are written as well.
    """
    options = options or ExportOptions()
    os.makedirs(out_dir, exist_ok=True)
    drawing = drawing or build_drawing(state.labels, settings)
    labels = np.asarray(state.labels)
    written: list[str] = []
    if options.pdf_key:
        p = os.path.join(out_dir, f"{name}_colors.pdf")
        write_color_key(p, state, drawing, settings, name)
        written.append(p)
    if not options.mirror:
        return written + _export_set(state, settings, out_dir, name, options, drawing, labels)
    h, v = options.mirror == "horizontal", options.mirror == "vertical"
    if options.also_unmirrored:
        written += _export_set(state, settings, out_dir, name, options, drawing, labels)
    written += _export_set(state, settings, out_dir, name + "_mirrored", options,
                           mirror_drawing(drawing, h, v), mirror_labels(labels, h, v),
                           note=f"Mirrored {'left-right' if h else 'top-bottom'}; "
                                "numbers are not mirrored.")
    return written


def color_stats(state: DocumentState, mm_per_px: float):
    """(patches, area in cm²) per palette color."""
    labels = np.asarray(state.labels)
    n = len(state.palette)
    counts = np.bincount(labels.ravel(), minlength=256)[:n]
    return patch_counts(labels, n), counts * mm_per_px ** 2 / 100


def write_color_key(path: str, state: DocumentState, drawing: Drawing, settings: Settings,
                    title: str = "") -> None:
    """The A4 color key PDF for printing."""
    from .color_key_pdf import write_color_key_pdf

    patches, areas = color_stats(state, drawing.mm_per_px)
    fw, fh = drawing.figure_size
    info = [f"Figure {fw / 10:.1f} x {fh / 10:.1f} cm, total area {areas.sum():.0f} cm\u00b2"]
    write_color_key_pdf(path, state.palette, patches, areas, title, info)


def _export_set(state: DocumentState, settings: Settings, out_dir: str, name: str,
                options: ExportOptions, drawing: Drawing, labels: np.ndarray,
                note: str = "") -> list[str]:
    """Write one set of files (laser files, previews, color key) for `drawing`."""
    from PIL import Image

    from .render import render_drawing, render_legend

    pl = placement(drawing, settings)
    paths = laser_paths(drawing, settings, pl.apply)
    written: list[str] = []
    if options.svg:
        p = os.path.join(out_dir, name + ".svg")
        write_svg(p, drawing, settings, paths)
        written.append(p)
    if options.dxf:
        p = os.path.join(out_dir, name + ".dxf")
        write_dxf(p, drawing, settings, paths)
        written.append(p)
    if options.previews:
        mm = drawing.mm_per_px
        for suffix, colored in (("numbers", False), ("painted", True)):
            p = os.path.join(out_dir, f"{name}_{suffix}.png")
            scale = min(2.0, 6000 / max(state.labels.shape))
            Image.fromarray(render_drawing(drawing, labels, state.palette, mm, scale,
                                           colored)).save(p)
            written.append(p)
        p = os.path.join(out_dir, f"{name}_colors.png")
        Image.fromarray(render_legend(state.palette)).save(p)
        written.append(p)

    patches, areas = color_stats(state, drawing.mm_per_px)
    fw, fh = drawing.figure_size
    summary = [
        "Paint by numbers" + (f"  ({note})" if note else ""),
        f"Sheet: {_fmt(settings.sheet_w_mm)} x {_fmt(settings.sheet_h_mm)} mm",
        f"Figure: {_fmt(fw)} x {_fmt(fh)} mm"
        + (f", rotated {_fmt(pl.angle)} deg clockwise: {_fmt(pl.width)} x {_fmt(pl.height)} mm"
           if pl.angle else "")
        + f" at ({_fmt(pl.x)}, {_fmt(pl.y)}) mm on the sheet"
        + ("" if pl.fits else "  WARNING: does not fit the sheet with the margin"),
        f"{int(patches.sum())} patches to paint in {len(state.palette)} colors",
        f"{len(drawing.outline)} cut path(s), {len(drawing.lines)} engraved line(s), "
        f"{len(drawing.numbers)} number(s)"
        + (f", {drawing.misfits} too big for their region" if drawing.misfits else ""),
        "Laser paths: {after[paths]} paths with {after[vertices]} points "
        "(without curves and joining: {before[paths]} paths, {before[vertices]} points)"
        .format(**paths.stats)
        + (f"; travel between paths {travel_length(paths.lines + paths.numbers + paths.cut) / 1000:.1f} m"),
        f"Colors: {CUT_COLOR} cut, {LINES_COLOR} engrave lines, {NUMBERS_COLOR} engrave numbers"
        + (f", {SHEET_COLOR} sheet outline (do not output)" if settings.sheet_outline else ""),
        "",
        "Colors (number, hex, patches, area):",
    ]
    for i, c in enumerate(state.palette):
        summary.append(f"{i + 1:3d}  {hex_color(c)}  {patches[i]:4d} patches  {areas[i]:.0f} cm²")
    p = os.path.join(out_dir, f"{name}_colors.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(summary) + "\n")
    written.append(p)
    return written
