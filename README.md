# Paint by numbers

Turn an image into a laser-cut paint-by-numbers piece: the outline of the figure is cut out of the sheet, and the lines between colors and the color numbers are engraved. The defaults are set for a 640 × 1220 mm sheet of plywood.

1. **Mask**: choose what is part of the figure. When an image is opened, the background connected to the image border is removed and only the largest piece is kept, which also drops a separate signature. Then:
   - **Brush**: drag to paint parts out or back in. Use `[` and `]` to change the brush size.
   - **Wand**: click to remove or add an area of similar color, such as background enclosed between spokes. Hold Ctrl or Shift while clicking to do the opposite.
   - **Keep largest piece**, **Fill holes**, **Remove thin parts** (parts too fragile to cut) and **Fill notches**.
2. **Colors**: reduce the figure's colors with k-means, a fixed palette, median cut or octree. The background is not counted.
3. **Clean up**: remove patches too small for a number, remove small patches, open, close, or smooth. Right-click a patch to paint it as another color or to exclude it. **Paint by hand** fixes what is left:
   - **Brush**: paint the chosen color.
   - **Fix brush**: paint over a hole, speck or ragged edge, and it is filled with the colors around it.
   - **Fill patch**: click a patch to give it the chosen color, or drag from a patch onto another to give the second the first one's color (no need to choose the color first).
   - Ctrl+click picks the color under the mouse; clicking a color in the Palette tab chooses it too. Only the figure is painted (the outline is the mask's job), and every stroke can be undone.
4. **Upscale** (in the Size & export tab): resample the working image by a factor, to work on a finer grid with the same base image. **Pixel blocks** turns every pixel into an n × n block. Bilinear, bicubic and Lanczos interpolate the image instead, and the mask and color borders are smoothed rather than blocky. Re-apply the colors afterwards to use the smoother image. Resampling is a history step, so it can be undone. Sizes in px (brush, cleanup) then mean less mm; the mm hints next to them update.
5. **Vector**: **Vectorize** turns the patches into shapes, smoothed with the Smoothing of the Paths section. The shapes tile the figure exactly: neighbors share each border, so every border is one engraved line. The views draw the shapes at screen resolution, and numbers are placed in the final shapes. Then edit the shapes (sizes in mm):
   - **Remove small patches**: merge patches smaller than an area, or too small for their number, into the neighbor with the longest shared border.
   - **Grow or shrink a color**, **Remove thin parts** of a color, **Fill notches** in a color. The neighbors give or take the space; the outline stays.
   - **Outline**: grow or shrink the whole figure.
   - **Smooth borders** again, all or those of one color.
   - **Paint patches**, tools for changing the layout by hand (brush radius in mm, `[` / `]` to resize, Ctrl+click picks the color, every stroke can be undone):
     - **Fill**: drag from a patch onto another, or click patches with the chosen color.
     - **Brush**: paint the chosen color; the stroke is a smooth shape taken from whatever was under it. It stays inside the figure unless **Brush can grow the figure** is on.
     - **Fix brush**: what you paint over goes to the nearest patches around it, so thin connections, specks and ragged edges disappear.
     - **Eraser**: cut away from the figure.
   - Right-click a patch to paint it as another color, merge it into its neighbor or remove it from the figure.

   While the figure is vectorized the pixel tabs (Mask, Colors, Clean up) are locked; undo Vectorize to use them again. The shapes are saved in the project.
6. **Size & export**: set the figure size (the size of the figure itself, not of the whole image, so background around it does not count), its rotation on the sheet (**Fit to sheet** makes it as big as the sheet allows, and with **Rotate to fit bigger** it tries every angle), the sheet size, the margin and the range of number heights. Numbers are as big as fits in their region. Numbers that don't fit at the smallest height are shown in red.

Views (keys 1 to 4): Original + mask, Reduced colors, Paint by numbers, Painted preview. Click a color in the Palette tab, or a patch on the canvas, to highlight that color. The Palette tab counts the patches (areas to paint, one number each) per color and in total. Every step goes into the history (Ctrl+Z / Ctrl+Shift+Z). Projects save as `.pbn`.

Mouse: the wheel zooms; drag with the middle or right button to pan (with any tool), or with the left button in the Pan tool. A right click without dragging opens the patch menu. The wheel never changes a setting in the side panels; it scrolls the panel instead. **View > Display settings** sets the transparency background and the mask color.

## Export

- `name.svg` and `name.dxf`, at real size in mm, with the figure rotated by the set angle and centered on the sheet. Everything is hairlines:
  - red `#ff0000` / layer `CUT`: the outline
  - blue `#0000ff` / layer `ENGRAVE_LINES`: the lines between colors. Shared borders are a single line, so nothing is engraved twice.
  - black `#000000` / layer `ENGRAVE_NUMBERS`: the numbers, in a single-stroke font, so they can be engraved as lines
  - green `#00c000` / layer `SHEET`: the sheet outline. It is only a reference, so set it to not output (it can be turned off).

  The paths are made for a laser that should keep moving (Paths section of the Size & export tab):
  - **Smoothing** blurs each traced line along its length, so the pixel steps disappear. The points where three colors meet stay put. For upscaled pixel blocks, set it to about the block size.
  - **Curves**: each line is written as a few cubic Bézier curves (SVG `C`, DXF `SPLINE`) within the **path tolerance**, instead of many short straight pieces. Where an engraved line meets the outline, the cut passes exactly through that point. **DXF curves as Polylines** writes short straight pieces instead, for software that can't read splines.
  - **Long strokes**: engraved lines that meet are joined into one stroke, continuing into the straightest line, without drawing anything twice.
  - **Order**: each stroke starts near where the last one ended. The `_colors.txt` reports the paths, points and travel.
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

- `pbn/core/pipeline.py`: what the document holds at each stage (image, mask, colors, shapes) and the results built from it. Every step is a function from one document state to the next; the drawing, export and statistics use the shapes when there are any and the pixels otherwise, so the steps can be reordered without changing the code that uses the result.
- `pbn/core/`: the processing code, with no Qt dependency: mask, quantize, cleanup, vectorize (boundary tracing, smoothing, number placement, stroke font), vector (the shapes and their edits), paint (hand painting), curves (Bézier fitting), toolpath (joining and ordering the laser paths), render, export, history, project I/O.
- `pbn/gui/`: the PySide6 interface.
