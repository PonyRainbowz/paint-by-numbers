"""Self-test of a built Patchwork: `Patchwork --selftest OUT_DIR`.

Runs every step on a generated image without showing a window, writes the export files
and selftest.log to OUT_DIR, and exits with 0 when everything worked. Used after
building the executable, to catch libraries that the bundle left out.
"""
from __future__ import annotations

import os
import sys
import traceback


def _image():
    import numpy as np

    yy, xx = np.mgrid[:240, :320]
    img = np.full((240, 320, 3), 245, np.uint8)
    img[(yy - 120) ** 2 + (xx - 160) ** 2 < 100 ** 2] = (200, 40, 40)
    img[(yy - 110) ** 2 + (xx - 150) ** 2 < 40 ** 2] = (30, 60, 200)
    img[(yy - 170) ** 2 + (xx - 200) ** 2 < 25 ** 2] = (20, 160, 60)
    noise = np.random.default_rng(0).integers(-8, 9, img.shape)
    return np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)


def _steps(out_dir: str, log):
    import numpy as np
    from PIL import Image

    from .core import mask, pipeline, project_io, quantize, resample
    from .core.export import ExportOptions, export
    from .core.model import DocumentState, Settings

    path = os.path.join(out_dir, "selftest.png")
    Image.fromarray(_image()).save(path)
    img = quantize.load_image(path)
    log(f"load: {img.shape}")
    m = mask.keep_largest(mask.auto_background(img, 30))
    log(f"mask: {m.mean():.2f} of the image")
    labels, pal = quantize.quantize_masked(img, m, method="kmeans", k=4)
    log(f"k-means: {len(pal)} colors")
    state = DocumentState(source=img, original=img, mask=m, labels=labels, palette=tuple(pal))
    state = resample.resample_state(state, 1.5, "lanczos")
    log(f"scale: {state.labels.shape}")
    settings = Settings(width_mm=200)
    state = pipeline.vectorize(state, settings)
    log(f"vectorize: {len(state.vector.faces)} shapes")
    files = export(state, settings, out_dir, "selftest", ExportOptions(mirror="horizontal",
                                                                      also_unmirrored=True))
    names = sorted(os.path.basename(f) for f in files)
    log(f"export: {', '.join(names)}")
    for need in ("selftest.dxf", "selftest.svg", "selftest_colors.pdf"):
        assert need in names, f"{need} was not written"
    proj = os.path.join(out_dir, "selftest.patchwork")
    project_io.save_project(proj, state.source, state, settings)
    _, back, _ = project_io.load_project(proj)
    assert np.array_equal(np.asarray(back.labels), np.asarray(state.labels))
    log("project: saved and opened")
    return path


def _gui(path: str, log):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from .gui.main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setOrganizationName("PatchworkSelfTest")
    app.setApplicationName("PatchworkSelfTest")
    win = MainWindow()
    win.show()
    win.load_image(path)
    app.processEvents()
    log("window: opened an image")
    win.close()


def run(out_dir: str) -> int:
    os.makedirs(out_dir, exist_ok=True)
    lines: list[str] = []

    def log(msg: str) -> None:
        lines.append(msg)
        print(msg, flush=True)

    ok = True
    try:
        _gui(_steps(out_dir, log), log)
    except Exception:
        ok = False
        log(traceback.format_exc())
    log("SELFTEST OK" if ok else "SELFTEST FAILED")
    with open(os.path.join(out_dir, "selftest.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return 0 if ok else 1
