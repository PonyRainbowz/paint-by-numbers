import os

import numpy as np

from pbn.core import cleanup, mask, quantize
from pbn.core.export import ExportOptions, export
from pbn.core.model import EXCLUDED, DocumentState, Settings
from pbn.core.vectorize import boundary_chains, build_drawing, remove_unnumberable


def two_colors():
    labels = np.full((40, 60), EXCLUDED, dtype=np.uint8)
    labels[5:35, 5:30] = 0
    labels[5:35, 30:55] = 1
    return labels


def test_shared_boundary_is_one_line():
    chains = boundary_chains(two_colors())
    inner = [p for p, outline in chains if not outline]
    assert len(inner) == 1
    p = inner[0]
    assert np.allclose(p[:, 0], 30) and {p[0, 1], p[-1, 1]} == {5, 35}
    outline = [p for p, o in chains if o]
    # The outline is split where the inner line meets it, into two pieces.
    assert len(outline) == 2


def test_drawing_outline_is_closed_and_numbered():
    s = Settings(width_mm=60, min_font_mm=2, max_font_mm=10)
    d = build_drawing(two_colors(), s)
    assert len(d.outline) == 1 and np.allclose(d.outline[0][0], d.outline[0][-1])
    assert sorted(n.text for n in d.numbers) == ["1", "2"]
    assert d.misfits == 0


def test_remove_unnumberable_keeps_mask():
    labels = two_colors()
    labels[10:12, 10:12] = 1  # tiny patch
    out = remove_unnumberable(labels, 1.0, 3.0)
    assert (out[10:12, 10:12] == 0).all()
    assert ((out == EXCLUDED) == (labels == EXCLUDED)).all()


def test_masked_cleanup_and_quantize_respect_mask():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (30, 30, 3), dtype=np.uint8)
    m = np.zeros((30, 30), dtype=bool)
    m[5:25, 5:25] = True
    labels, pal = quantize.quantize_masked(img, m, method="kmeans", k=3)
    assert ((labels == EXCLUDED) == ~m).all() and len(pal) == 3
    out = cleanup.masked(cleanup.majority_filter, labels, 2)
    assert ((out == EXCLUDED) == ~m).all()


def test_auto_background_and_keep_largest():
    img = np.full((50, 50, 3), 255, dtype=np.uint8)
    img[10:40, 10:40] = (200, 0, 0)
    img[20:25, 20:25] = 255     # enclosed white stays part of the figure
    img[45:48, 45:48] = (0, 0, 0)  # "signature"
    m = mask.keep_largest(mask.auto_background(img, 30))
    assert m[22, 22] and m[15, 15] and not m[46, 46] and not m[0, 0]


def test_export_writes_files(tmp_path):
    labels = two_colors()
    st = DocumentState(mask=labels != EXCLUDED, labels=labels, palette=((255, 0, 0), (0, 0, 255)))
    files = export(st, Settings(width_mm=60), str(tmp_path), "t", ExportOptions())
    names = {os.path.basename(p) for p in files}
    assert {"t.svg", "t.dxf", "t_colors.txt", "t_numbers.png"} <= names
    svg = (tmp_path / "t.svg").read_text()
    assert 'width="640mm"' in svg and 'id="cut"' in svg


def test_resample_blocks_and_smooth():
    from pbn.core.resample import resample_state

    labels = two_colors()
    img = np.zeros(labels.shape + (3,), dtype=np.uint8)
    img[labels == 1] = 255
    st = DocumentState(source=img, mask=labels != EXCLUDED, labels=labels, palette=((0, 0, 0), (255, 255, 255)))
    b = resample_state(st, 3, "blocks")
    assert b.source.shape == (120, 180, 3) and b.labels.shape == (120, 180)
    assert (b.labels[::3, ::3] == labels).all() and (b.labels[1::3, 2::3] == labels).all()
    assert ((b.labels == EXCLUDED) == ~b.mask).all()
    s = resample_state(st, 2.5, "bicubic")
    assert s.labels.shape == (100, 150) and len(s.palette) == 2
    assert ((s.labels == EXCLUDED) == ~s.mask).all()


def test_view_style_background_and_mask():
    from pbn.core.render import ViewStyle, checker, render_mask

    solid = checker((4, 4), style=ViewStyle(background="solid", bg_color1=(255, 0, 255)))
    assert (solid == (255, 0, 255)).all()
    board = checker((4, 4), 2, ViewStyle(bg_color1=(0, 0, 0), bg_color2=(9, 9, 9)))
    assert tuple(board[0, 0]) == (0, 0, 0) and tuple(board[0, 2]) == (9, 9, 9)

    image = np.full((5, 5, 3), 200, np.uint8)
    mask = np.zeros((5, 5), bool)
    mask[2, 2] = True
    out = render_mask(image, mask, ViewStyle(mask_color=(0, 255, 0), mask_opacity=1.0,
                                             show_edge=False))
    assert tuple(out[0, 0]) == (0, 255, 0) and tuple(out[2, 2]) == (200, 200, 200)
    clear = render_mask(image, mask, ViewStyle(mask_opacity=0.0, show_edge=False))
    assert (clear == image).all()

    s = ViewStyle(mask_color=(1, 2, 3))
    assert ViewStyle.from_dict(s.to_dict()) == s


def test_mirrored_export_keeps_numbers_readable(tmp_path):
    from pbn.core.vectorize import build_drawing, mirror_drawing, text_strokes

    labels = two_colors()
    settings = Settings(width_mm=60)
    d = build_drawing(labels, settings)
    m = mirror_drawing(d, horizontal=True)
    for a, b in zip(d.outline, m.outline):
        assert np.allclose(b[:, 0], d.width_mm - a[:, 0]) and np.allclose(b[:, 1], a[:, 1])
    for a, b in zip(d.numbers, m.numbers):
        assert np.isclose(b.x, d.width_mm - a.x) and b.y == a.y and b.text == a.text
        # Same glyph shapes as a normally drawn number at the new spot: not mirrored.
        for s, t in zip(b.strokes, text_strokes(a.text, b.x, b.y, a.height)):
            assert np.allclose(s, t)

    st = DocumentState(mask=labels != EXCLUDED, labels=labels, palette=((255, 0, 0), (0, 0, 255)))
    files = export(st, settings, str(tmp_path), "t",
                   ExportOptions(mirror="horizontal", also_unmirrored=True))
    names = {os.path.basename(p) for p in files}
    assert {"t.svg", "t_mirrored.svg", "t_mirrored.dxf", "t_mirrored_numbers.png"} <= names
    only = export(st, settings, str(tmp_path / "only"), "t", ExportOptions(mirror="vertical"))
    assert "t.svg" not in {os.path.basename(p) for p in only}


def test_size_is_the_figure_not_the_image():
    labels = two_colors()  # figure spans x 5..55 of a 60 px wide image
    d = build_drawing(labels, Settings(width_mm=100))
    assert np.isclose(d.mm_per_px, 2.0)
    assert np.allclose(d.figure_size, (100, 60))
    assert np.allclose(d.bounds, (10, 10, 110, 70))


def test_best_fit_rotates_only_when_it_helps():
    from pbn.core.fit import best_fit, figure_hull, rotated_size

    # A diagonal bar: turning it upright lets it be much bigger on a tall sheet.
    m = np.zeros((100, 100), bool)
    for i in range(90):
        m[5 + i, max(0, 2 + i):min(100, 10 + i)] = True
    hull = figure_hull(m)
    angle, mm = best_fit(hull, 100, 400)
    _, mm0 = best_fit(hull, 100, 400, rotate=False)
    assert mm > 1.5 * mm0 and angle != 0
    w, h = rotated_size(hull, angle)
    assert w * mm <= 100 + 1e-6 and h * mm <= 400 + 1e-6

    # A square gains nothing from turning, so it stays put.
    sq = np.zeros((50, 50), bool)
    sq[10:40, 10:40] = True
    assert best_fit(figure_hull(sq), 100, 100)[0] == 0


def test_export_rotates_and_centers_the_figure(tmp_path):
    from pbn.core.export import placement

    labels = two_colors()  # 50 x 30 px figure
    settings = Settings(width_mm=500, sheet_w_mm=340, sheet_h_mm=540, margin_mm=10)
    d = build_drawing(labels, settings)
    assert not placement(d, settings).fits      # 500 mm wide does not fit 320 mm
    settings.rotation_deg = 90
    pl = placement(d, settings)
    assert pl.fits and np.isclose(pl.width, 300, atol=1) and np.isclose(pl.height, 500, atol=1)
    pts = np.concatenate([pl.apply(p) for p in d.outline])
    assert np.allclose(pts.min(axis=0), (20, 20), atol=1)
    assert np.allclose(pts.max(axis=0), (320, 520), atol=1)

    st = DocumentState(mask=labels != EXCLUDED, labels=labels, palette=((255, 0, 0), (0, 0, 255)))
    export(st, settings, str(tmp_path), "t", ExportOptions(previews=False))
    assert "rotated 90 deg" in (tmp_path / "t_colors.txt").read_text()
    # The mirrored copy turns the other way and lands in the same footprint.
    from pbn.core.vectorize import mirror_drawing

    mirrored = placement(mirror_drawing(d), settings)
    assert mirrored.angle == -90 and mirrored.fits


def test_remove_unnumberable_leaves_no_red_numbers():
    from scipy import ndimage

    from pbn.core import quantize
    from pbn.core.vectorize import place_numbers

    rng = np.random.default_rng(1)
    img = ndimage.gaussian_filter(rng.random((150, 200, 3)) * 255, (3, 3, 0))
    img = ((img - img.min()) * (255.0 / np.ptp(img))).astype(np.uint8)
    yy, xx = np.mgrid[:150, :200]
    m = ((yy - 75) / 65) ** 2 + ((xx - 100) / 90) ** 2 < 1
    labels, pal = quantize.quantize_masked(img, m, method="kmeans", k=8)
    mm = 0.8
    assert any(not n.fits for n in place_numbers(labels, mm, 5, 18))
    out = remove_unnumberable(labels, mm, 5)
    assert not any(not n.fits for n in place_numbers(out, mm, 5, 18))
    assert ((out == EXCLUDED) == ~m).all()

    # Every patch too small: no crash, one patch is kept to fill from.
    tiny = remove_unnumberable(labels, 0.05, 5)
    assert ((tiny == EXCLUDED) == ~m).all()


def test_patch_counts():
    from pbn.core.regions import patch_counts

    labels = two_colors()
    labels[10:14, 10:14] = 1          # an island of color 2 inside color 1
    assert list(patch_counts(labels, 2)) == [1, 2]
    assert list(patch_counts(labels, 3)) == [1, 2, 0]


def test_color_key_pdf(tmp_path):
    labels = two_colors()
    st = DocumentState(mask=labels != EXCLUDED, labels=labels, palette=((255, 0, 0), (0, 0, 255)))
    files = export(st, Settings(width_mm=60), str(tmp_path), "t", ExportOptions(previews=False))
    assert "t_colors.pdf" in {os.path.basename(p) for p in files}
    pdf = (tmp_path / "t_colors.pdf").read_bytes()
    assert pdf.startswith(b"%PDF-1.4") and pdf.rstrip().endswith(b"%%EOF")
    assert b"/MediaBox [0 0 595.28 841.89]" in pdf and b"1 0 0 rg" in pdf  # A4, red swatch
    assert "2 patches to paint" in (tmp_path / "t_colors.txt").read_text(encoding="utf-8")

    # Many colors flow onto more pages.
    from pbn.core.color_key_pdf import write_color_key_pdf

    write_color_key_pdf(str(tmp_path / "many.pdf"), [(i, i, i) for i in range(40)], [1] * 40)
    assert b"/Count 2" in (tmp_path / "many.pdf").read_bytes()
