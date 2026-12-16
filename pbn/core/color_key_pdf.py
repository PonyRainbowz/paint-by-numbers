"""A4 color key as a vector PDF: one row per color with swatch, number, codes, patches and area.

Written directly as PDF (built-in Helvetica, filled rectangles), so it needs no extra
library and prints the colors exactly as their RGB values.
"""
from __future__ import annotations

import datetime as _dt

from .model import hex_color

MM = 72 / 25.4
A4_W, A4_H = 210 * MM, 297 * MM
MARGIN = 15 * MM
ROW_H = 11 * MM
SWATCH_W, SWATCH_H = 24 * MM, 8 * MM
HEADER_H = 30 * MM  # title block on the first page
TABLE_HEAD_H = 8 * MM


# Advance widths (1/1000 em) of Helvetica and Helvetica-Bold for ASCII 32..126 (from the AFMs).
_W_REG = [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278,
          *[556] * 10, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778,
          722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667,
          667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222,
          222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500,
          334, 260, 334, 584]
_W_BOLD = [278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278,
           *[556] * 10, 333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667, 611, 778,
           722, 278, 556, 722, 611, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667,
           667, 611, 333, 278, 333, 584, 556, 333, 556, 611, 556, 611, 556, 333, 611, 611, 278,
           278, 556, 278, 889, 611, 611, 611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500,
           389, 280, 389, 584]


def text_width(s: str, size: float, bold: bool = False) -> float:
    table = _W_BOLD if bold else _W_REG
    return sum(table[ord(c) - 32] if 32 <= ord(c) <= 126 else (333 if c == "\u00b2" else 556)
               for c in s) * size / 1000


def _text(s: str) -> str:
    """A PDF string literal in WinAnsi encoding."""
    out = []
    for ch in s.encode("cp1252", errors="replace"):
        c = chr(ch)
        if c in "()\\":
            out.append("\\" + c)
        elif 32 <= ch < 127:
            out.append(c)
        else:
            out.append(f"\\{ch:03o}")
    return "(" + "".join(out) + ")"


def _fmt(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


class _Page:
    def __init__(self):
        self.ops: list[str] = []

    def text(self, x, y, s, size=10, bold=False, align="left"):
        width = text_width(s, size, bold)
        if align == "right":
            x -= width
        elif align == "center":
            x -= width / 2
        self.ops.append(f"BT /{'F2' if bold else 'F1'} {_fmt(size)} Tf {_fmt(x)} {_fmt(y)} Td "
                        f"{_text(s)} Tj ET")

    def rect(self, x, y, w, h, fill=None, stroke=(0.4, 0.4, 0.4), lw=0.5):
        ops = [f"{_fmt(lw)} w"]
        if fill is not None:
            ops.append("{} {} {} rg".format(*(_fmt(c / 255) for c in fill)))
        if stroke is not None:
            ops.append("{} {} {} RG".format(*(_fmt(c) for c in stroke)))
        op = "B" if fill is not None and stroke is not None else ("f" if fill is not None else "S")
        ops.append(f"{_fmt(x)} {_fmt(y)} {_fmt(w)} {_fmt(h)} re {op}")
        self.ops.append(" ".join(ops) + " 0 g 0 G")

    def line(self, x0, y0, x1, y1, gray=0.75, lw=0.4):
        self.ops.append(f"{_fmt(lw)} w {_fmt(gray)} G {_fmt(x0)} {_fmt(y0)} m "
                        f"{_fmt(x1)} {_fmt(y1)} l S 0 G")


def write_color_key_pdf(path: str, palette, patches=None, areas_cm2=None, title: str = "",
                        info: list[str] | None = None) -> None:
    """Write the color key. `patches` and `areas_cm2` are per color (optional)."""
    n = len(palette)
    # Column x positions (left edges, or right edges for numbers).
    x_sw = MARGIN
    x_nr = x_sw + SWATCH_W + 6 * MM
    x_hex = x_nr + 16 * MM
    x_rgb = x_hex + 28 * MM
    x_patch_r = x_rgb + 52 * MM
    x_area_r = A4_W - MARGIN - 22 * MM
    x_check = A4_W - MARGIN - 8 * MM

    pages: list[_Page] = []
    i = 0
    while i < n or not pages:
        page = _Page()
        pages.append(page)
        y = A4_H - MARGIN
        if len(pages) == 1:
            page.text(MARGIN, y - 16, "Color key" + (f": {title}" if title else ""), 18, True)
            y -= 26
            lines = list(info or [])
            total = int(sum(patches)) if patches is not None else None
            summary = f"{n} colors" + (f", {total} patches to paint" if total is not None else "")
            for s in [summary] + lines:
                y -= 13
                page.text(MARGIN, y, s, 10)
            y = A4_H - MARGIN - HEADER_H
        # Table head
        y -= TABLE_HEAD_H
        page.text(x_sw, y + 2, "Color", 9, True)
        page.text(x_nr, y + 2, "Nr", 9, True)
        page.text(x_hex, y + 2, "Hex", 9, True)
        page.text(x_rgb, y + 2, "RGB", 9, True)
        if patches is not None:
            page.text(x_patch_r, y + 2, "Patches", 9, True, "right")
        if areas_cm2 is not None:
            page.text(x_area_r, y + 2, "Area (cm²)", 9, True, "right")
        page.text(x_check + 4 * MM, y + 2, "Done", 9, True, "center")
        page.line(MARGIN, y - 3, A4_W - MARGIN, y - 3, 0.3, 0.8)
        y -= 3
        while i < n and y - ROW_H >= MARGIN + 10 * MM:
            c = tuple(int(v) for v in palette[i][:3])
            y -= ROW_H
            mid = y + ROW_H / 2
            page.rect(x_sw, mid - SWATCH_H / 2, SWATCH_W, SWATCH_H, fill=c)
            page.text(x_nr, mid - 5, str(i + 1), 14, True)
            page.text(x_hex, mid - 3.5, hex_color(c), 10)
            page.text(x_rgb, mid - 3.5, "{}, {}, {}".format(*c), 10)
            if patches is not None:
                page.text(x_patch_r, mid - 3.5, str(int(patches[i])), 10, align="right")
            if areas_cm2 is not None:
                page.text(x_area_r, mid - 3.5, f"{areas_cm2[i]:.0f}", 10, align="right")
            page.rect(x_check, mid - 3.5 * MM, 7 * MM, 7 * MM)
            page.line(MARGIN, y, A4_W - MARGIN, y)
            i += 1
    stamp = _dt.date.today().isoformat()
    for k, page in enumerate(pages):
        page.text(MARGIN, MARGIN, f"Paint by numbers  ·  {stamp}", 8)
        page.text(A4_W - MARGIN, MARGIN, f"Page {k + 1} of {len(pages)}", 8, align="right")
    _write(path, pages)


def _write(path: str, pages: list[_Page]) -> None:
    objs: list[bytes] = []

    def add(body: bytes) -> int:
        objs.append(body)
        return len(objs)

    font = b"<< /Type /Font /Subtype /Type1 /BaseFont /%s /Encoding /WinAnsiEncoding >>"
    f1 = add(font % b"Helvetica")
    f2 = add(font % b"Helvetica-Bold")
    pages_id = len(objs) + 1 + 2 * len(pages)  # reserved after content and page objects
    page_ids = []
    for p in pages:
        data = "\n".join(p.ops).encode("latin-1")
        content = add(b"<< /Length %d >>\nstream\n" % len(data) + data + b"\nendstream")
        page_ids.append(add(
            b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %s %s] /Contents %d 0 R "
            b"/Resources << /Font << /F1 %d 0 R /F2 %d 0 R >> >> >>"
            % (pages_id, _fmt(A4_W).encode(), _fmt(A4_H).encode(), content, f1, f2)))
    kids = b" ".join(b"%d 0 R" % k for k in page_ids)
    assert add(b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(pages))) == pages_id
    catalog = add(b"<< /Type /Catalog /Pages %d 0 R >>" % pages_id)

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for k, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % k + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objs) + 1, catalog, xref)
    with open(path, "wb") as f:
        f.write(out)
