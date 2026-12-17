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


def test_bezier_fit_stays_within_tolerance_and_keeps_points():
    from shapely.geometry import LineString, Point

    from pbn.core.curves import fit_beziers, flatten, is_closed

    t = np.linspace(0, 2 * np.pi, 400)
    wave = np.column_stack([t * 20, 10 * np.sin(t)])
    path = fit_beziers(wave, 0.1, keep=[123])
    assert 1 < len(path) < 40
    curve = LineString(flatten(path, 0.002))
    assert max(curve.distance(Point(p)) for p in wave) < 0.11
    assert np.allclose(path[0][0], wave[0]) and np.allclose(path[-1][-1], wave[-1])
    assert any(np.allclose(seg[0], wave[123]) for seg in path)  # kept point is a curve end
    # Smooth through the kept point: the handles on both sides line up.
    i = next(k for k, seg in enumerate(path) if np.allclose(seg[0], wave[123]))
    a, b = path[i - 1][3] - path[i - 1][2], path[i][1] - path[i][0]
    assert np.isclose(a @ b / np.linalg.norm(a) / np.linalg.norm(b), 1.0)

    circle = np.column_stack([np.cos(t), np.sin(t)]) * 30
    circle[-1] = circle[0]
    loop = fit_beziers(circle, 0.05)
    assert is_closed(loop) and len(loop) <= 12
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], float)
    sq = fit_beziers(square, 0.05)
    assert sorted(tuple(seg[0]) for seg in sq) == sorted(map(tuple, square[:4]))  # corners kept


def test_join_strokes_uses_every_line_once():
    from pbn.core.curves import polyline_path
    from pbn.core.toolpath import join_strokes, order_paths

    # A plus sign (4 lines meeting in the middle) and a separate line.
    c = (5.0, 5.0)
    lines = [polyline_path([c, end]) for end in ((0, 5), (10, 5), (5, 0), (5, 10))]
    lines.append(polyline_path([(20, 0), (20, 10)]))
    strokes = join_strokes(lines)
    assert len(strokes) == 3  # straight through the middle twice, and the separate line
    assert sum(len(s) for s in strokes) == 5
    for s in strokes:  # each stroke is continuous
        for a, b in zip(s[:-1], s[1:]):
            assert np.allclose(a[-1], b[0])
    ordered, _ = order_paths(strokes, start=(20, 11))
    assert np.allclose(ordered[0][0][0], (20, 10))  # nearest end first, reversed


def test_laser_files_have_curves():
    import ezdxf

    from pbn.core.export import write_dxf, write_svg
    from pbn.core.vectorize import build_drawing

    yy, xx = np.mgrid[:80, :80]
    labels = np.where((yy - 40) ** 2 + (xx - 40) ** 2 < 35 ** 2, 0, EXCLUDED).astype(np.uint8)
    labels[(yy - 40) ** 2 + (xx - 40) ** 2 < 15 ** 2] = 1
    d = build_drawing(labels, Settings(width_mm=100))
    import tempfile, os
    with tempfile.TemporaryDirectory() as tmp:
        write_svg(os.path.join(tmp, "a.svg"), d, Settings(width_mm=100))
        svg = open(os.path.join(tmp, "a.svg")).read()
        assert " C " in svg
        write_dxf(os.path.join(tmp, "a.dxf"), d, Settings(width_mm=100))
        types = {(e.dxftype(), e.dxf.layer) for e in ezdxf.readfile(os.path.join(tmp, "a.dxf")).modelspace()}
        assert ("SPLINE", "CUT") in types and ("SPLINE", "ENGRAVE_LINES") in types
        write_dxf(os.path.join(tmp, "b.dxf"), d, Settings(width_mm=100, dxf_curves="polyline"))
        types = {e.dxftype() for e in ezdxf.readfile(os.path.join(tmp, "b.dxf")).modelspace()}
        assert "SPLINE" not in types


def test_paint_fix_and_fill_stay_inside_the_figure():
    from pbn.core.paint import fill_patch, fix, paint

    labels = np.full((40, 40), EXCLUDED, np.uint8)
    labels[5:35, 5:35] = 0
    labels[5:35, 20:35] = 1
    labels[12:14, 10:12] = 2                     # a speck of color 2 inside color 0
    area = np.zeros((40, 40), bool)
    area[0:40, 0:8] = True                       # reaches outside the figure

    painted = paint(labels, area, 1)
    assert (painted[:, :5] == EXCLUDED).all()    # outside untouched
    assert (painted[5:35, 5:8] == 1).all()

    speck = np.zeros((40, 40), bool)
    speck[11:15, 9:13] = True
    fixed = fix(labels, speck)
    assert (fixed[12:14, 10:12] == 0).all()      # filled from its surroundings
    assert set(np.unique(fixed[speck])) <= {0}   # only colors that were next to it
    assert (fixed == EXCLUDED).sum() == (labels == EXCLUDED).sum()

    edge = np.zeros((40, 40), bool)
    edge[3:8, 3:8] = True                        # straddles the outline
    assert (fix(labels, edge) == EXCLUDED).sum() == (labels == EXCLUDED).sum()

    filled = fill_patch(labels, 20, 25, 0)
    assert (filled[5:35, 20:35] == 0).all() and filled[12, 10] == 2
    assert np.array_equal(fill_patch(labels, 0, 0, 1), labels)  # outside: nothing


def _tiling_ok(vm):
    """No overlaps, no gaps, and every shared border appears once in the lines."""
    import shapely

    from pbn.core import vector as V

    polys = vm.polygons
    assert all(p.is_valid for p in polys)
    assert abs(sum(p.area for p in polys) - vm.figure().area) < 1e-2  # rounding only
    outline, lines = V.edges(vm)
    per = sum(p.length for p in polys)
    inner = sum(shapely.LineString(ln).length for ln in lines)
    out = sum(shapely.LineString(o).length for o in outline)
    assert abs(per - (2 * inner + out)) < 1e-6 * per


def _blobs():
    from scipy import ndimage

    rng = np.random.default_rng(3)
    f = ndimage.gaussian_filter(rng.normal(size=(120, 100)), 6)
    q = np.digitize(f, np.quantile(f, [0.25, 0.5, 0.75])).astype(np.uint8)
    yy, xx = np.mgrid[:120, :100]
    q[((yy - 60) / 57) ** 2 + ((xx - 50) / 47) ** 2 > 1] = EXCLUDED
    q[50:60, 40:55] = EXCLUDED  # a hole
    return q


def test_vectorize_tiles_the_figure_and_edits_keep_it_exact():
    from pbn.core import vector as V

    q = _blobs()
    vm = V.vectorize(q, 1.5)
    _tiling_ok(vm)
    assert abs(vm.figure().area - (q != EXCLUDED).sum()) < 0.03 * (q != EXCLUDED).sum()
    assert len(V.edges(vm)[0]) == 2  # outside and the hole
    assert (V.rasterize(vm) == q).mean() > 0.9
    fig = vm.figure().area
    c = int(np.bincount(vm.colors).argmax())
    for out in (V.grow_color(vm, c, 2), V.shrink_color(vm, c, 2), V.open_color(vm, c, 1.5),
                V.close_color(vm, c, 1.5), V.smooth_borders(vm, 2, c)):
        _tiling_ok(out)
        assert len(V.edges(out)[0]) == 2           # no gap turned into a hole to cut
    for out in (V.grow_color(vm, c, 2), V.shrink_color(vm, c, 2), V.open_color(vm, c, 1.5),
                V.close_color(vm, c, 1.5)):
        assert abs(out.figure().area - fig) < 0.01  # the outline stays (smoothing moves it)
    grown = V.grow_color(vm, c, 2)
    assert grown.areas(4)[c] > vm.areas(4)[c]
    assert V.shrink_color(vm, c, 2).areas(4)[c] < vm.areas(4)[c]
    small = V.remove_small(vm, 60)
    _tiling_ok(small)
    assert min(p.area for p in small.polygons) >= 60 and abs(small.figure().area - fig) < 1e-3
    _tiling_ok(V.offset_outline(vm, 2))
    assert V.offset_outline(vm, 2).figure().area > fig > V.offset_outline(vm, -2).figure().area
    i = 0
    merged = V.merge_face(vm, i)
    assert len(merged.faces) < len(vm.faces) and abs(merged.figure().area - fig) < 1e-3
    assert V.delete_face(vm, i).figure().area < fig
    nb = vm.neighbors(i)[0][0]
    recolored = V.recolor_face(vm, i, vm.faces[nb][1])  # joins its neighbor
    assert len(recolored.faces) < len(vm.faces)
    back = V.from_json(V.to_json(vm))
    assert all(a.equals(b) for a, b in zip(back.polygons, vm.polygons))


def test_pixel_edits_drop_the_shapes_and_projects_keep_them(tmp_path):
    from pbn.core import pipeline
    from pbn.core.project_io import load_project, save_project

    q = _blobs()
    st = DocumentState(source=np.zeros(q.shape + (3,), np.uint8), mask=q != EXCLUDED,
                       labels=q, palette=((255, 0, 0), (0, 255, 0), (0, 0, 255), (9, 9, 9)))
    assert pipeline.stage(st) == "colors"
    v = pipeline.vectorize(st, Settings())
    assert pipeline.stage(v) == "vector" and v.labels.shape == q.shape
    assert pipeline.stage(v.evolve(palette=v.palette)) == "vector"   # recolor keeps them
    assert v.evolve(labels=q).vector is None                         # pixel edits drop them
    d = pipeline.build(v, Settings(width_mm=200))
    assert len(d.numbers) == len(v.vector.faces) and d.outline and d.lines
    patches, areas = pipeline.color_stats(v, 2.0)
    assert patches.sum() == len(v.vector.faces)
    save_project(str(tmp_path / "p.pbn"), v.source, v, Settings())
    _, loaded, _ = load_project(str(tmp_path / "p.pbn"))
    assert loaded.vector is not None and len(loaded.vector.faces) == len(v.vector.faces)


def test_vector_brush_fix_and_eraser():
    from pbn.core import vector as V

    vm = V.vectorize(_blobs(), 1.5)
    fig = vm.figure().area
    c = int(np.bincount(vm.colors).argmax())
    stroke = V.stroke_area([(20, 30), (40, 40), (60, 35)], 4)
    inside = V._inter(stroke, vm.figure())

    painted = V.paint_area(vm, stroke, c)
    _tiling_ok(painted)
    assert abs(painted.figure().area - fig) < 0.01  # stays inside the figure
    covered = sum(V._inter(p, inside).area for p, cc in painted.faces if cc == c)
    assert covered > 0.999 * inside.area

    outside = V.stroke_area([(0, 60), (10, 60)], 5)
    assert V.paint_area(vm, outside, c, grow_figure=True).figure().area > fig + 10

    fixed = V.fix_area(vm, stroke)
    _tiling_ok(fixed)
    assert abs(fixed.figure().area - fig) < 0.01
    assert len(V.edges(fixed)[0]) == 2

    erased = V.erase_area(vm, stroke)
    _tiling_ok(erased)
    assert abs(erased.figure().area - (fig - inside.area)) < 0.5

    far = V.stroke_area([(-50, -50)], 3)
    assert V.paint_area(vm, far, c) is vm and V.fix_area(vm, far) is vm  # no change


def test_mask_change_drops_colors_without_pixels():
    img = np.zeros((20, 20, 3), np.uint8)
    img[:, 10:] = 200
    labels = (np.arange(20)[None, :] >= 10).repeat(20, 0).astype(np.uint8)
    s = DocumentState(source=img, mask=np.ones((20, 20), bool), labels=labels,
                      palette=((0, 0, 0), (200, 200, 200)))
    m = np.zeros((20, 20), bool)
    m[:, 12:] = True
    out = mask.apply_mask(s, img, m, "Mask")
    assert out.palette == ((200, 200, 200),)
    assert set(np.unique(out.labels)) == {0, EXCLUDED}


def test_every_step_tool_exists_and_shortcuts_are_unique_per_step():
    from pbn.gui.steps import STEPS, TOOLS

    assert STEPS[0].key == "image" and STEPS[-1].key == "export"
    for st in STEPS:
        assert st.tools[0] == "pan"
        assert all(t in TOOLS for t in st.tools)
        keys = [TOOLS[t].shortcut for t in st.tools]
        assert len(keys) == len(set(keys)), st.key


def test_scale_is_relative_to_the_image_as_opened(tmp_path):
    from pbn.core.project_io import load_project, save_project
    from pbn.core.resample import resample_state

    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (40, 60, 3), dtype=np.uint8)
    labels = (np.arange(60)[None, :] >= 30).repeat(40, 0).astype(np.uint8)
    st = DocumentState(source=img, mask=np.ones((40, 60), bool), labels=labels,
                       palette=((0, 0, 0), (255, 255, 255)))
    once = resample_state(st, 0.5, "lanczos")
    twice = resample_state(once, 0.5, "lanczos")
    assert once.source.shape == twice.source.shape == (20, 30, 3)
    assert np.array_equal(once.source, twice.source)
    assert twice.labels.shape == (20, 30) and twice.scale == 0.5

    up = resample_state(twice, 2, "blocks")
    assert up.source.shape == (80, 120, 3) and up.labels.shape == (80, 120)
    back = resample_state(up, 1, "lanczos")
    assert np.array_equal(back.source, img) and back.original is None

    save_project(str(tmp_path / "p.patchwork"), up.source, up, Settings())
    _, loaded, _ = load_project(str(tmp_path / "p.patchwork"))
    assert np.array_equal(loaded.original, img) and loaded.scale == 2
    assert resample_state(loaded, 0.5, "lanczos").source.shape == (20, 30, 3)


def test_sheet_view_places_the_piece_like_the_export():
    from pbn.core.fit import figure_hull, place
    from pbn.core.render import render_sheet

    img = np.zeros((40, 80, 3), np.uint8)
    img[:] = (0, 200, 0)
    m = np.zeros((40, 80), bool)
    m[10:30, 20:60] = True  # the piece: 40 x 20 px
    hull = figure_hull(m)
    sv = render_sheet(img, m, hull, 5.0, 90, 300, 400, 10)  # 200 x 100 mm, turned upright
    R, offset, x, y, w, h, fits = place(hull * 5.0, 90, 300, 400, 10)
    assert fits and sv.fits and abs(w - 100) < 1e-6 and abs(h - 200) < 1e-6
    green = np.all(sv.image == (0, 200, 0), axis=2)
    ys, xs = np.nonzero(green)
    mx = (np.array([xs.min(), xs.max() + 1]) - sv.origin[0]) / sv.px_per_mm
    my = (np.array([ys.min(), ys.max() + 1]) - sv.origin[1]) / sv.px_per_mm
    assert np.allclose(mx, [x, x + w], atol=2) and np.allclose(my, [y, y + h], atol=2)
    # Too big: the view grows to show the overhang.
    big = render_sheet(img, m, hull, 20.0, 0, 300, 400, 10)
    assert not big.fits and big.origin[0] > big.image.shape[1] * 0.04 + 1


def test_brush_can_grow_the_piece_and_eraser_cuts_it():
    from pbn.core import paint

    labels = np.full((20, 20), EXCLUDED, np.uint8)
    labels[5:15, 5:15] = 0
    area = np.zeros((20, 20), bool)
    area[8:10, 12:18] = True  # half in, half out of the piece
    kept = paint.paint(labels, area, 1)
    assert (kept[8:10, 12:15] == 1).all() and (kept[8:10, 15:18] == EXCLUDED).all()
    grown = paint.paint(labels, area, 1, grow=True)
    assert (grown[8:10, 12:18] == 1).all()
    cut = paint.erase(grown, area)
    assert (cut[8:10, 12:18] == EXCLUDED).all() and (cut[5:8, 5:15] == 0).all()
    import pytest
    with pytest.raises(ValueError):
        paint.erase(labels, labels != EXCLUDED)
