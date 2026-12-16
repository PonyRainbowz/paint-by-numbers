"""Write the laser file (SVG, DXF), previews and the color key."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from .fit import rotation_matrix
from .model import DocumentState, Settings, hex_color
from .regions import patch_counts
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


def _path_d(points: np.ndarray, pl: Placement) -> str:
    p = pl.apply(points)
    closed = len(p) > 2 and np.allclose(p[0], p[-1])
    if closed:
        p = p[:-1]
    pts = " L ".join(f"{_fmt(x)},{_fmt(y)}" for x, y in p)
    return f"M {pts}" + (" Z" if closed else "")


def write_svg(path: str, drawing: Drawing, settings: Settings) -> None:
    pl = placement(drawing, settings)
    w, h = settings.sheet_w_mm, settings.sheet_h_mm
    sw = 'stroke-width="0.1" fill="none" stroke-linecap="round" stroke-linejoin="round"'
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_fmt(w)}mm" height="{_fmt(h)}mm" '
        f'viewBox="0 0 {_fmt(w)} {_fmt(h)}">',
        '<desc>Paint by numbers. Red: cut. Blue: engrave lines. Black: engrave numbers. '
        'Green: sheet outline, reference only.</desc>',
    ]
    if settings.sheet_outline:
        out.append(f'<g id="sheet" stroke="{SHEET_COLOR}" {sw}>'
                   f'<rect x="0" y="0" width="{_fmt(w)}" height="{_fmt(h)}"/></g>')
    out.append(f'<g id="engrave_lines" stroke="{LINES_COLOR}" {sw}>')
    lines = list(drawing.lines) + (list(drawing.outline) if settings.engrave_outline else [])
    out += [f'<path d="{_path_d(p, pl)}"/>' for p in lines]
    out.append("</g>")
    out.append(f'<g id="engrave_numbers" stroke="{NUMBERS_COLOR}" {sw}>')
    out += [f'<path d="{_path_d(s, pl)}"/>' for n in drawing.numbers for s in n.strokes]
    out.append("</g>")
    out.append(f'<g id="cut" stroke="{CUT_COLOR}" {sw}>')
    out += [f'<path d="{_path_d(p, pl)}"/>' for p in drawing.outline]
    out.append("</g>")
    out.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def write_dxf(path: str, drawing: Drawing, settings: Settings) -> None:
    import ezdxf

    pl = placement(drawing, settings)
    doc = ezdxf.new("R2010", setup=True)
    doc.units = ezdxf.units.MM
    doc.header["$INSUNITS"] = ezdxf.units.MM
    doc.layers.add("CUT", color=1)
    doc.layers.add("ENGRAVE_LINES", color=5)
    doc.layers.add("ENGRAVE_NUMBERS", color=7)
    doc.layers.add("SHEET", color=3)
    msp = doc.modelspace()
    H = settings.sheet_h_mm

    def add(points, layer):
        p = pl.apply(points)
        closed = len(p) > 2 and np.allclose(p[0], p[-1])
        if closed:
            p = p[:-1]
        msp.add_lwpolyline([(float(x), float(H - y)) for x, y in p], close=closed,
                           dxfattribs={"layer": layer})

    if settings.sheet_outline:
        msp.add_lwpolyline([(0, 0), (settings.sheet_w_mm, 0), (settings.sheet_w_mm, H), (0, H)],
                           close=True, dxfattribs={"layer": "SHEET"})
    for p in drawing.lines:
        add(p, "ENGRAVE_LINES")
    if settings.engrave_outline:
        for p in drawing.outline:
            add(p, "ENGRAVE_LINES")
    for n in drawing.numbers:
        for s in n.strokes:
            add(s, "ENGRAVE_NUMBERS")
    for p in drawing.outline:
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
    written: list[str] = []
    if options.svg:
        p = os.path.join(out_dir, name + ".svg")
        write_svg(p, drawing, settings)
        written.append(p)
    if options.dxf:
        p = os.path.join(out_dir, name + ".dxf")
        write_dxf(p, drawing, settings)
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
