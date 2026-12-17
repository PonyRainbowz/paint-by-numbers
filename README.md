# Patchwork

Turn an image into a laser-cut paint-by-numbers piece: the outline of the piece (a figure, a Christmas tree, or the whole image) is cut out of the sheet, and the lines between colors and the color numbers are engraved. The defaults are set for a 640 × 1220 mm sheet of plywood.

## Working in Patchwork

The bar at the top shows the seven steps; the panel on the left belongs to the current step. A ✓ marks a step that is done. Steps that need an earlier one are greyed out until then, and **Next** at the bottom of each panel (or Ctrl+Right, or Ctrl+1 to Ctrl+7) moves on. Each step shows its own view of the image, and you can still switch views by hand (keys 1 to 4: Original + mask, Colors, Lines and numbers, Painted preview).

Above the image is the tool bar with the tools of the current step only (the same buttons are in the step's panel), and under the image a line says what the mouse does with the chosen tool. Leaving a step puts the tool back to **Pan**. The tools have the same keys in every step: H pan, B brush, E eraser, M magic brush, G fill, W wand, I pick colors, and `[` / `]` change the brush size.

The status bar shows what is running, whether a preview is being updated, the stage (Image, Pixels or Shapes), the size of the piece (red when it doesn't fit the sheet) and the number of patches to paint.

Sizes (brushes, cleanup and mask operations) are in mm of the finished piece, with the matching number of image pixels next to them in grey, so they follow the size set in the Size step. While you mask, the Mask panel shows how big the masked part is at the current width.

1. **Image**: open an image or a project. Images open at full size; a large image (longer side over 3000 px) gets a warning, because every step is slower on it. **Scale** makes the image bigger or smaller, with the mask and colors: scale a small image up so the lines come out smoother, or a big one down so it is faster. **Smooth (Lanczos)** is the default and gives smooth edges; Bicubic and Bilinear are softer variants; **Pixel blocks** keeps every pixel as a hard n × n square, for pixel art. The factor is always relative to the image as it was opened (the project keeps that image), so scaling again replaces the earlier scale instead of adding to it, and 1× brings back the original. Re-apply the colors afterwards to use the scaled image. Scaling is a history step, so it can be undone.
2. **Mask** (optional): without a mask the whole image is the piece. To cut out just a part, such as a figure or a Christmas tree:
   - **Remove background**: removes the background connected to the image border and keeps the largest piece, which also drops a separate signature. **Use the whole image** undoes all masking.
   - **Brush**: drag with the left button to paint into the piece, with the right button to paint out of it.
   - **Wand**: click to add an area of similar color, right-click to remove it, such as background enclosed between spokes.
   - **Keep largest piece**, **Fill holes**, **Remove thin parts** (parts too fragile to cut) and **Fill notches**.
3. **Size**: the width and height of the piece, which is the masked part (or the whole image without a mask), so background around it does not count. Also its rotation on the sheet (**Fit to sheet** makes it as big as the sheet allows, and with **Rotate to fit bigger** it tries every angle), the sheet size and the margin. Because the size is that of the masked part, set it after masking; changing the mask in the Mask step keeps the width. In the steps after Size the scale stays put instead: when a brush or the eraser changes the outline, the piece grows or shrinks in mm, and if it no longer fits the sheet a warning offers to fit it to the sheet again (with the same sheet, margin and rotation settings), undo the edit, or keep it. The Export step shows whether the piece fits and has a **Fit to sheet again** button too. The image shows the piece **on the sheet** while you are in this step: rotated and centered as it will be exported, with its cut outline, the sheet and the margin. When it doesn't fit, the margin and sheet edge turn red and you see how far it sticks out. This view only appears in the Size step.
4. **Colors**: reduce the piece's colors with k-means, a fixed palette, median cut or octree. The background is not counted. **Your colors** is the list of paints you own: the fixed palette uses it, and clustered colors can be snapped to it. Add colors with **Add…** or with the **Pick colors** tool.
5. **Clean up** (optional):
   - **Paint by hand**, with the tool buttons in the panel or above the image:
     - **Fill**: click a patch to give it the chosen color, or drag from a patch onto another to give the second the first one's color (no need to choose the color first).
     - **Brush**: paint the chosen color.
     - **Magic brush**: paint over a hole, speck or ragged edge, and it is filled with the colors around it.
     - **Eraser**: cut away from the piece, such as a protrusion in the outline.
     - With **Brush can grow the piece** (on by default) the brush also paints past the edge of the piece, so it can fill a notch in the outline; the mask follows.
     - Ctrl+click picks the color under the mouse; clicking a color in the Palette tab chooses it too. Every stroke can be undone. The panel describes the tool that is chosen.
   - **Clean up automatically**, on all colors or on one (**Work on**):
     - **Remove small patches**: patches with a smaller area (mm²) are filled with the colors around them.
     - **Remove patches too small for their number**.
     - **Remove thin parts**: lines, spurs and narrow bridges thinner than this go to the colors around them.
     - **Fill narrow gaps**: cracks and notches narrower than this are filled in each patch; separate patches stay separate.
     - **Smooth edges**: every pixel takes the most common color within this width.
   - Right-click a patch to paint it as another color or to exclude it.
6. **Shapes**: **Vectorize** turns the patches into shapes, smoothed with the Smoothing of the Paths section. The shapes tile the piece exactly: neighbors share each border, so every border is one engraved line. The views draw the shapes at screen resolution, and numbers are placed in the final shapes. Then edit the shapes:
   - **Fill**, **Brush**, **Magic brush** and **Eraser** (buttons in the panel or above the image), the hand tools for changing the layout. The brush stroke is a smooth shape taken from whatever was under it, and with **Brush can grow the piece** (on by default) it can paint past the edge to add to the piece. With the magic brush, what you paint over goes to the nearest patches around it, so thin connections, specks and ragged edges disappear. The eraser cuts away from the piece.
   - **Remove small patches**: merge patches smaller than an area, or too small for their number, into the neighbor with the longest shared border.
   - **Grow or shrink a color**, **Remove thin parts** of a color, **Fill notches** in a color. The neighbors give or take the space; the outline stays.
   - **Outline** grows or shrinks the whole piece, and **Smooth borders** smooths again, all borders or those of one color.
   - Right-click a patch to paint it as another color, merge it into its neighbor or remove it from the piece.

   Once the piece is vectorized, the pixel steps (Mask, Colors, Clean up) are locked. Opening one shows a banner with **Undo Vectorize**, which goes back in the history to just before it. The shapes are saved in the project.
7. **Export**: the range of number heights (numbers are as big as fits in their patch; those that don't fit at the smallest height are shown in red), the paths, and **Export laser files** and **Save color key PDF**.

Click a color in the Palette tab, or a patch on the canvas with the Pan tool, to highlight that color. The Palette tab counts the patches (areas to paint, one number each) per color and in total. Every change goes into the history (Ctrl+Z / Ctrl+Shift+Z). Projects save as `.patchwork`; older `.pbn` projects still open.

Mouse: the wheel zooms; drag with the middle button to pan (with any tool), with the right button in every tool except the mask brush and wand (where the right button removes), or with the left button in the Pan tool. A right click without dragging opens the patch menu. The wheel never changes a setting in the side panels; it scrolls the panel instead. **View > Display settings** sets the transparency background and the mask color.

## Export

- `name.svg` and `name.dxf`, at real size in mm, with the piece rotated by the set angle and centered on the sheet. Everything is hairlines:
  - red `#ff0000` / layer `CUT`: the outline
  - blue `#0000ff` / layer `ENGRAVE_LINES`: the lines between colors. Shared borders are a single line, so nothing is engraved twice.
  - black `#000000` / layer `ENGRAVE_NUMBERS`: the numbers, in a single-stroke font, so they can be engraved as lines
  - green `#00c000` / layer `SHEET`: the sheet outline. It is only a reference, so set it to not output (it can be turned off).

  The paths are made for a laser that should keep moving (Paths section of the Export step; with fine-tuning for Smoothing, Path tolerance, DXF curves and Long strokes):
  - **Smoothing** blurs each traced line along its length, so the pixel steps disappear. The points where three colors meet stay put. For scaled-up pixel blocks, set it to about the block size.
  - **Curves**: each line is written as a few cubic Bézier curves (SVG `C`, DXF `SPLINE`) within the **path tolerance**, instead of many short straight pieces. Where an engraved line meets the outline, the cut passes exactly through that point. **DXF curves as Polylines** writes short straight pieces instead, for software that can't read splines.
  - **Long strokes**: engraved lines that meet are joined into one stroke, continuing into the straightest line, without drawing anything twice.
  - **Order**: each stroke starts near where the last one ended. The `_colors.txt` reports the paths, points and travel.
- `name_numbers.png`, `name_painted.png`: previews.
- `name_colors.png`, `name_colors.txt`: the color key, with the number of patches and the area per color.
- `name_colors.pdf`: the color key on A4 to print: a swatch, number, hex and RGB code, patch count, area and a check box per color. **File > Save color key PDF** (Ctrl+P) saves it on its own.

## Windows

Download `Patchwork-windows.zip` from the [Releases](../../releases) page, unzip it anywhere and run `Patchwork\Patchwork.exe`. Nothing needs to be installed. Windows may warn that the app is from an unknown publisher (it is not signed): click **More info**, then **Run anyway**.

## Run from source (Linux, macOS, Windows)

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
./run.sh [image.png | project.patchwork]
```

Tests: `.venv/bin/pytest`

## Building the Windows version

- **On GitHub**: push a version tag, e.g. `git tag v1.0 && git push origin v1.0`. The *Windows build* workflow (`.github/workflows/windows.yml`) builds, tests and zips the app on a Windows machine and attaches `Patchwork-windows.zip` to a release of that tag. It can also be started by hand on the Actions tab; the zip is then a download on the run's page.
- **On a Windows PC**: install Python 3.11 or newer from python.org, then run `packaging\build_windows.bat` in the repository. It makes a clean environment in `.build-venv`, builds with PyInstaller, runs the self-test and writes `dist\Patchwork-windows.zip`.

`packaging/patchwork.spec` is the PyInstaller setup; the same spec builds a Linux version (`pyinstaller packaging/patchwork.spec` gives `dist/Patchwork/Patchwork`). `Patchwork --selftest DIR` runs every step on a generated image without a window and writes the results and `selftest.log` to DIR; exit code 0 means everything works.

## Layout

- `pbn/core/pipeline.py`: what the document holds at each stage (image, mask, colors, shapes) and the results built from it. Every step is a function from one document state to the next; the drawing, export and statistics use the shapes when there are any and the pixels otherwise, so the steps can be reordered without changing the code that uses the result.
- `pbn/core/`: the processing code, with no Qt dependency: mask, quantize, cleanup, vectorize (boundary tracing, smoothing, number placement, stroke font), vector (the shapes and their edits), paint (hand painting), curves (Bézier fitting), toolpath (joining and ordering the laser paths), render, export, history, project I/O.
- `pbn/gui/`: the PySide6 interface. `steps.py` lists the steps and the tools of each step; the window, step bar, tool bar and hint line are built from it.
