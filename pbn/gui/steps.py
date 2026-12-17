"""The workflow steps and the canvas tools each step offers.

The window, the step bar, the tool bar and the hint line under the canvas all read
these tables, so a step or tool is added or moved here.
"""
from __future__ import annotations

from dataclasses import dataclass

from .canvas import BRUSH, CLICK, PAN


@dataclass(frozen=True)
class Step:
    key: str
    title: str
    blurb: str                 # one line under the title of the step's panel
    view: str                  # the view shown when the step is opened ("sheet": the piece
                               # on the sheet, only in that step)
    tools: tuple[str, ...]     # canvas tools, in tool bar order
    optional: bool = False
    pixels: bool = False       # edits pixels, so locked once the figure has shapes


STEPS = [
    Step("image", "Image",
         "Open an image or a saved project.",
         "original", ("pan",)),
    Step("mask", "Mask",
         "Cut the piece out of the image, such as a figure or a Christmas tree. Without a "
         "mask the whole image is the piece.",
         "original", ("pan", "mask_brush", "wand"),
         optional=True, pixels=True),
    Step("size", "Size",
         "How big the piece will be, and where it goes on the sheet.",
         "sheet", ("pan",)),
    Step("colors", "Colors",
         "Reduce the image to the colors to paint.",
         "quantized", ("pan", "pick"), pixels=True),
    Step("cleanup", "Clean up",
         "Optional: remove small patches and fix spots by hand.",
         "quantized", ("pan", "fill", "brush", "fix", "erase"), optional=True, pixels=True),
    Step("shapes", "Shapes",
         "Turn the patches into smooth shapes and edit them.",
         "quantized", ("pan", "fill", "brush", "fix", "erase")),
    Step("export", "Export",
         "Numbers, laser paths and the files for the laser.",
         "numbers", ("pan",)),
]
STEP_KEYS = [s.key for s in STEPS]


def step(key: str) -> Step:
    return STEPS[STEP_KEYS.index(key)]


@dataclass(frozen=True)
class Tool:
    key: str
    label: str
    shortcut: str
    mode: str          # canvas mode: PAN, CLICK or BRUSH
    action: str        # what a left click or drag does, for the hint line ({color} filled in)
    right: bool = False  # the right button does the opposite (instead of panning)


TOOLS = {t.key: t for t in [
    Tool("pan", "Pan", "H", PAN, "Left drag: pan · Click: highlight a color"),
    Tool("mask_brush", "Brush", "B", BRUSH,
         "Left drag: paint into the piece · Right drag: paint out of it", right=True),
    Tool("wand", "Wand", "W", CLICK,
         "Click: add the area of similar color · Right-click: remove it", right=True),
    Tool("pick", "Pick colors", "I", CLICK, "Click: add the color under the mouse to the list"),
    Tool("fill", "Fill", "G", CLICK,
         "Click: fill a patch with {color} · Drag from a patch onto another: give it "
         "that color · Ctrl+click: pick a color"),
    Tool("brush", "Brush", "B", BRUSH, "Left drag: paint {color} · Ctrl+click: pick a color"),
    Tool("fix", "Magic brush", "M", BRUSH,
         "Left drag: what you paint over takes the colors around it"),
    Tool("erase", "Eraser", "E", BRUSH, "Left drag: cut away from the piece"),
]}

ALWAYS = "Right or middle drag: pan · Wheel: zoom · F: fit"
ALWAYS_RIGHT = "Middle drag: pan · Wheel: zoom · F: fit"
BRUSH_KEYS = " · [ ]: brush size"
