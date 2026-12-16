# Paint by numbers

Turn an image into a laser-cut paint-by-numbers piece: the outline of the figure is cut out of the sheet, and the lines between colors and the color numbers are engraved. The defaults are set for a 640 × 1220 mm sheet of plywood.

1. **Mask**: choose what is part of the figure. When an image is opened, the background connected to the image border is removed and only the largest piece is kept, which also drops a separate signature. Then:
   - **Brush**: drag to paint parts out or back in. Use `[` and `]` to change the brush size.
   - **Wand**: click to remove or add an area of similar color, such as background enclosed between spokes. Hold Ctrl or Shift while clicking to do the opposite.
   - **Keep largest piece**, **Fill holes**, **Remove thin parts** (parts too fragile to cut) and **Fill notches**.
2. **Colors**: reduce the figure's colors with k-means, a fixed palette, median cut or octree. The background is not counted.
3. **Clean up**: remove patches too small for a number, remove small patches, open, close, or smooth. Right-click a patch to paint it as another color or to exclude it.
4. **Upscale** (in the Size & export tab): resample the working image by a factor, to work on a finer grid with the same base image. **Pixel blocks** turns every pixel into an n × n block. Bilinear, bicubic and Lanczos interpolate the image instead, and the mask and color borders are smoothed rather than blocky. Re-apply the colors afterwards to use the smoother image. Resampling is a history step, so it can be undone. Sizes in px (brush, cleanup) then mean less mm; the mm hints next to them update.
5. **Size & export**: set the figure size (the size of the figure itself, not of the whole image, so background around it does not count), its rotation on the sheet (**Fit to sheet** makes it as big as the sheet allows, and with **Rotate to fit bigger** it tries every angle), the sheet size, the margin and the range of number heights. Numbers are as big as fits in their region. Numbers that don't fit at the smallest height are shown in red.

Views (keys 1 to 4): Original + mask, Reduced colors, Paint by numbers, Painted preview. Click a color in the Palette tab, or a patch on the canvas, to highlight that color. The Palette tab counts the patches (areas to paint, one number each) per color and in total. Every step goes into the history (Ctrl+Z / Ctrl+Shift+Z). Projects save as `.pbn`.

## Export

- `name.svg` and `name.dxf`, at real size in mm, with the figure rotated by the set angle and centered on the sheet. Everything is hairlines:
  - red `#ff0000` / layer `CUT`: the outline
  - blue `#0000ff` / layer `ENGRAVE_LINES`: the lines between colors. Shared borders are a single line, so nothing is engraved twice.
  - black `#000000` / layer `ENGRAVE_NUMBERS`: the numbers, in a single-stroke font, so they can be engraved as lines
  - green `#00c000` / layer `SHEET`: the sheet outline. It is only a reference, so set it to not output (it can be turned off).
- `name_numbers.png`, `name_painted.png`: previews.
- `name_colors.png`, `name_colors.txt`: the color key, with the number of patches and the area per color.
- `name_colors.pdf`: the color key on A4 to print: a swatch, number, hex and RGB code, patch count, area and a check box per color. **File > Save color key PDF** (Ctrl+P) saves it on its own.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
./run.sh [image.png | project.pbn]
```

Tests: `.venv/bin/pytest`

## Layout

- `pbn/core/`: the processing code, with no Qt dependency: mask, quantize, cleanup, vectorize (boundary tracing, number placement, stroke font), render, export, history, project I/O.
- `pbn/gui/`: the PySide6 interface.
