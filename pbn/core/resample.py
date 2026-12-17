"""Scale a document up (for smoother lines) or down (for speed)."""
from __future__ import annotations

import cv2
import numpy as np

from .model import EXCLUDED, DocumentState

# key, label, OpenCV interpolation
METHODS = [
    ("lanczos", "Smooth (Lanczos)", cv2.INTER_LANCZOS4),
    ("bicubic", "Bicubic", cv2.INTER_CUBIC),
    ("bilinear", "Bilinear", cv2.INTER_LINEAR),
    ("blocks", "Pixel blocks (hard n × n squares)", cv2.INTER_NEAREST),
]
_INTERP = {k: i for k, _, i in METHODS}


def new_shape(shape, factor: float) -> tuple[int, int]:
    h, w = shape[:2]
    return max(1, int(round(h * factor))), max(1, int(round(w * factor)))


def _is_int(factor: float) -> bool:
    return abs(factor - round(factor)) < 1e-9 and factor >= 1


def resample_image(image: np.ndarray, factor: float, method: str) -> np.ndarray:
    """Resize an RGB image. 'blocks' turns every pixel into an n × n block."""
    if method == "blocks" and _is_int(factor):
        n = int(round(factor))
        return np.repeat(np.repeat(image, n, axis=0), n, axis=1)
    h, w = new_shape(image.shape, factor)
    interp = _INTERP[method] if factor >= 1 or method == "blocks" else cv2.INTER_AREA
    out = cv2.resize(image, (w, h), interpolation=interp)
    return np.clip(out, 0, 255).astype(np.uint8)


def resample_labels(labels: np.ndarray, factor: float, smooth: bool,
                    shape: tuple[int, int] | None = None) -> np.ndarray:
    """Resize a label map by `factor`, or to `shape` (h, w) if given. Smooth: each label is
    resized as a soft mask and every pixel takes the strongest one, which gives smooth
    boundaries instead of blocks."""
    h, w = shape if shape is not None else new_shape(labels.shape, factor)
    if (h, w) == labels.shape[:2]:
        return labels
    if not smooth:
        H, W = labels.shape[:2]
        n = h // H
        if n >= 1 and h == n * H and w == n * W:  # a whole number of times as big: blocks
            return np.repeat(np.repeat(labels, n, axis=0), n, axis=1)
        return cv2.resize(labels, (w, h), interpolation=cv2.INTER_NEAREST)
    best = np.full((h, w), -1.0, dtype=np.float32)
    out = np.zeros((h, w), dtype=labels.dtype)
    for c in np.unique(labels):
        soft = cv2.resize((labels == c).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        better = soft > best
        out[better] = c
        best = np.maximum(best, soft)
    return out


def resample_state(state: DocumentState, factor: float, method: str) -> DocumentState:
    """Scale the document to `factor` times the image as it was opened.

    The image is always made from the original, so scaling again replaces the earlier
    scale instead of adding to it; the mask and colors are resized from where they are now.
    """
    from .quantize import compact_masked

    if state.source is None:
        raise ValueError("No image")
    smooth = method != "blocks"
    base = state.original if state.original is not None else state.source
    source = base if abs(factor - 1) < 1e-9 else resample_image(base, factor, method)
    shape = source.shape[:2]
    labels, palette = state.labels, state.palette
    if labels is not None:
        labels, palette = compact_masked(
            resample_labels(np.asarray(labels), factor, smooth, shape), palette)
        mask = labels != EXCLUDED
    else:
        mask = resample_labels(np.asarray(state.mask).astype(np.uint8), factor, smooth,
                               shape).astype(bool)
    name = dict((k, l) for k, l, _ in METHODS)[method].split(" (")[0]
    h, w = shape
    how = "" if factor <= 1 else f" ({name})"
    return state.evolve(source=source, mask=mask, labels=labels, palette=tuple(palette),
                        original=None if source is base else base,
                        scale=float(factor), scale_method=method,
                        description=f"Scale to {factor:g}×{how} → {w} × {h} px")
